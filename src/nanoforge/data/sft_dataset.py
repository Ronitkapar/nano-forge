from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from nanoforge.tokenizer.special_tokens import (
    ASSISTANT_TOKEN,
    END_TURN_TOKEN,
    EOT_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
)

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class SFTExample:
    instruction: str
    input_text: str
    output: str


def extract_python_blocks(text: str) -> list[str]:
    blocks = [m.group(1).strip() for m in CODE_BLOCK_RE.finditer(text)]
    return [b for b in blocks if b]


def is_valid_python_output(output: str) -> bool:
    """Verify Python syntax via ast.parse() on fenced blocks or raw code outputs."""
    text = output.strip()
    if not text:
        return False
    blocks = extract_python_blocks(text)
    if blocks:
        for block in blocks:
            try:
                ast.parse(block)
            except SyntaxError:
                return False
        return True
    if any(kw in text for kw in ("def ", "class ", "import ", "return ")):
        try:
            ast.parse(text)
            return True
        except SyntaxError:
            return False
    return True


def format_sft_prompt(
    instruction: str,
    input_text: str = "",
    system_prompt: str = "You are a concise Python coding assistant.",
) -> str:
    user_body = instruction.strip()
    if input_text and input_text.strip():
        user_body = f"{user_body}\n{input_text.strip()}"
    return (
        f"{SYSTEM_TOKEN}{system_prompt}{END_TURN_TOKEN}\n"
        f"{USER_TOKEN}{user_body}{END_TURN_TOKEN}\n"
        f"{ASSISTANT_TOKEN}"
    )


def build_sft_tokens_and_labels(
    example: SFTExample,
    tokenizer,
    max_seq_len: int = 1024,
    system_prompt: str = "You are a concise Python coding assistant.",
) -> tuple[list[int], list[int]] | None:
    """Tokenize an SFT pair and mask all prompt tokens (up to <|assistant|>) with -100."""
    prompt_str = format_sft_prompt(
        instruction=example.instruction,
        input_text=example.input_text,
        system_prompt=system_prompt,
    )
    response_str = f"{example.output.strip()}{END_TURN_TOKEN}{EOT_TOKEN}"

    prompt_ids = tokenizer.encode(prompt_str, allowed_special="all")
    response_ids = tokenizer.encode(response_str, allowed_special="all")

    input_ids = prompt_ids + response_ids
    if len(input_ids) > max_seq_len or len(response_ids) < 2:
        return None

    labels = [-100] * len(prompt_ids) + list(response_ids)
    return input_ids, labels


class SFTDataset(Dataset):
    """In-memory tokenized SFT dataset with verified prompt loss masking."""

    def __init__(
        self,
        examples: list[SFTExample],
        tokenizer,
        max_seq_len: int = 1024,
        system_prompt: str = "You are a concise Python coding assistant.",
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for ex in examples:
            item = build_sft_tokens_and_labels(
                ex,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                system_prompt=system_prompt,
            )
            if item is not None:
                self.samples.append(item)
        if not self.samples:
            raise ValueError("SFTDataset has 0 valid examples after length filtering.")

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path,
        tokenizer,
        max_seq_len: int = 1024,
        system_prompt: str = "You are a concise Python coding assistant.",
    ) -> SFTDataset:
        examples: list[SFTExample] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                examples.append(
                    SFTExample(
                        instruction=row.get("instruction", ""),
                        input_text=row.get("input", ""),
                        output=row.get("output", ""),
                    )
                )
        return cls(
            examples=examples,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            system_prompt=system_prompt,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def collate_sft_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_id: int,
) -> dict[str, torch.Tensor]:
    """Dynamically pad batch and produce next-token aligned (input_ids, targets, attention_mask)."""
    max_len = max(len(ids) for ids, _ in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, (ids, lbls) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long)
        attention_mask[i, :n] = 1

    return {
        "input_ids": input_ids[:, :-1].contiguous(),
        "targets": labels[:, 1:].contiguous(),
        "attention_mask": attention_mask[:, :-1].contiguous(),
    }


def prepare_sft_jsonl(
    output_dir: str | Path,
    val_ratio: float = 0.05,
    ast_filter: bool = True,
    seed: int = 42,
    synthetic: bool = False,
) -> tuple[Path, Path]:
    """Download, deduplicate, AST-filter, and split Python SFT datasets on CPU."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_examples: list[dict[str, str]] = []

    if synthetic:
        base_pairs = [
            (
                "Write a Python function to reverse a string.",
                "",
                "```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```",
            ),
            (
                "Write a Python function to check if a number is prime.",
                "",
                "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```",
            ),
            (
                "Write a Python function that returns the factorial of n.",
                "Assume n >= 0.",
                "```python\ndef factorial(n: int) -> int:\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n```",
            ),
        ]
        for idx in range(60):
            ins, inp, out = base_pairs[idx % len(base_pairs)]
            raw_examples.append({"instruction": f"{ins} (task {idx})", "input": inp, "output": out})
    else:
        from datasets import load_dataset

        print("[sft-data] Loading iamtarun/python_code_instructions_18k_alpaca...", flush=True)
        ds1 = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        n_ds1 = 0
        for row in ds1:
            n_ds1 += 1
            raw_examples.append(
                {
                    "instruction": str(row.get("instruction", "")).strip(),
                    "input": str(row.get("input", "")).strip(),
                    "output": str(row.get("output", "")).strip(),
                }
            )
        print(f"[sft-data] Loaded {n_ds1:,} rows from python_code_instructions_18k_alpaca", flush=True)

        print("[sft-data] Loading codeparrot/self-instruct-starcoder...", flush=True)
        try:
            ds2 = load_dataset("codeparrot/self-instruct-starcoder", split="curated")
        except Exception:  # noqa: BLE001
            ds2 = load_dataset("codeparrot/self-instruct-starcoder", split="train")
        n_ds2 = 0
        for row in ds2:
            instr = str(row.get("instruction", "") or row.get("prompt", "")).strip()
            out = str(row.get("output", "") or row.get("response", "")).strip()
            if instr and out:
                n_ds2 += 1
                raw_examples.append({"instruction": instr, "input": "", "output": out})
        print(f"[sft-data] Loaded {n_ds2:,} rows from self-instruct-starcoder (total raw: {len(raw_examples):,})", flush=True)

    seen_hashes: set[str] = set()
    cleaned: list[dict[str, str]] = []
    dropped_ast = 0
    dropped_dup = 0
    total_raw = max(1, len(raw_examples))
    start_t = time.monotonic()
    last_log = 0.0

    def _log_sft_progress(processed: int, force: bool = False) -> None:
        nonlocal last_log
        now = time.monotonic()
        if not force and (now - last_log) < 2.0:
            return
        last_log = now
        elapsed = max(1e-6, now - start_t)
        frac = min(1.0, processed / total_raw)
        pct = frac * 100.0
        bar_w = 24
        filled = round(frac * bar_w)
        bar = "#" * filled + "-" * (bar_w - filled)
        rate = processed / elapsed
        eta_s = max(0, int((total_raw - processed) / rate)) if rate > 0 and processed < total_raw else 0
        print(
            f"[sft-data] [{bar}] {pct:5.1f}% | {processed:,}/{total_raw:,} | "
            f"kept={len(cleaned):,} dup={dropped_dup:,} ast={dropped_ast:,} | "
            f"{rate:,.0f} ex/s | elapsed {int(elapsed)}s | ETA {eta_s}s",
            flush=True,
        )

    for idx, row in enumerate(raw_examples, start=1):
        if not row["instruction"] or not row["output"]:
            _log_sft_progress(idx)
            continue
        key = hashlib.sha256(
            (row["instruction"].lower() + "\n" + row["input"].lower()).encode("utf-8")
        ).hexdigest()
        if key in seen_hashes:
            dropped_dup += 1
            _log_sft_progress(idx)
            continue
        if ast_filter and not is_valid_python_output(row["output"]):
            dropped_ast += 1
            _log_sft_progress(idx)
            continue
        seen_hashes.add(key)
        cleaned.append(row)
        _log_sft_progress(idx)

    _log_sft_progress(len(raw_examples), force=True)

    rng = random.Random(seed)
    rng.shuffle(cleaned)
    n_val = max(1, int(len(cleaned) * val_ratio))
    val_rows = cleaned[:n_val]
    train_rows = cleaned[n_val:]

    train_path = out_dir / "train_sft.jsonl"
    val_path = out_dir / "val_sft.jsonl"
    for path, rows in ((train_path, train_rows), (val_path, val_rows)):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    print(
        f"[sft-data] Kept {len(cleaned):,} examples "
        f"(train={len(train_rows):,}, val={len(val_rows):,}, "
        f"dropped_dup={dropped_dup:,}, dropped_ast={dropped_ast:,})",
        flush=True,
    )
    return train_path, val_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deduplicated, AST-verified Python SFT JSONL files")
    parser.add_argument("--output-dir", type=str, default="artifacts/sft_data")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--no-ast-filter", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    train_path, val_path = prepare_sft_jsonl(
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        ast_filter=not args.no_ast_filter,
        seed=args.seed,
        synthetic=args.synthetic,
    )
    if (
        train_path.exists()
        and train_path.stat().st_size > 0
        and val_path.exists()
        and val_path.stat().st_size > 0
    ):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
