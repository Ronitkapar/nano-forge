from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from nanoforge.tokenizer.bpe import PYTHON_BPE_PATTERN, ByteLevelBPE, FastBPETokenizer
from nanoforge.tokenizer.special_tokens import SPECIAL_TOKENS


def iter_stratified_corpus(
    code_mb: float = 105.0,
    edu_mb: float = 45.0,
) -> Iterator[str]:
    """Stream a stratified 70/30 Python + FineWeb-Edu sample directly from Hugging Face."""
    from datasets import load_dataset

    code_limit = int(code_mb * 1024 * 1024)
    edu_limit = int(edu_mb * 1024 * 1024)

    print(f"[tokenizer] Streaming {code_mb:.1f} MB from codeparrot/codeparrot-clean...")
    code_ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    seen_bytes = 0
    for row in code_ds:
        text = row.get("content", "")
        if not text or len(text) < 100 or len(text) > 100_000:
            continue
        seen_bytes += len(text.encode("utf-8"))
        yield text
        if seen_bytes >= code_limit:
            break

    print(f"[tokenizer] Streaming {edu_mb:.1f} MB from HuggingFaceFW/fineweb-edu (sample-10BT)...")
    edu_ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    seen_bytes = 0
    for row in edu_ds:
        text = row.get("text", "")
        if not text or len(text) < 100:
            continue
        seen_bytes += len(text.encode("utf-8"))
        yield text
        if seen_bytes >= edu_limit:
            break


def train_rust_byte_level_bpe(
    text_iterator: Iterator[str],
    output_dir: str | Path,
    vocab_size: int = 16384,
) -> Path:
    """Train production 16,384-vocab Byte-Level BPE using HF Rust backend and verify parity."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bpe_vocab_size = vocab_size - len(SPECIAL_TOKENS)
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(PYTHON_BPE_PATTERN),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=bpe_vocab_size,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(text_iterator, trainer=trainer)
    tokenizer.add_special_tokens(list(SPECIAL_TOKENS))

    tok_json_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tok_json_path))
    tokenizer.model.save(str(out_dir))

    special_map = {tok: int(tokenizer.token_to_id(tok)) for tok in SPECIAL_TOKENS}
    meta = {
        "pattern": PYTHON_BPE_PATTERN,
        "special_tokens": special_map,
        "vocab_size": tokenizer.get_vocab_size(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    py_tok = ByteLevelBPE.load(out_dir)
    fast_tok = FastBPETokenizer(tok_json_path, special_map)
    sample = (
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1  # UTF-8 check: λ, π, 🚀\r\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        elif nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
        "<|endoftext|>"
    )
    py_ids = py_tok.encode(sample)
    fast_ids = fast_tok.encode(sample)
    if py_ids != fast_ids:
        raise RuntimeError(
            f"Parity mismatch! Python len={len(py_ids)} vs Rust len={len(fast_ids)}"
        )
    assert py_tok.decode(py_ids) == sample, "Lossless round-trip failed!"
    ratio = len(sample) / max(len(py_ids), 1)
    print(
        f"[tokenizer] Saved vocab_size={py_tok.vocab_size} to {out_dir} | "
        f"Parity: EXACT MATCH | Compression: {ratio:.2f} chars/tok"
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train nano-forge 16,384-vocab Byte-Level BPE")
    parser.add_argument("--output-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--code-mb", type=float, default=105.0)
    parser.add_argument("--edu-mb", type=float, default=45.0)
    args = parser.parse_args()

    corpus = iter_stratified_corpus(code_mb=args.code_mb, edu_mb=args.edu_mb)
    train_rust_byte_level_bpe(corpus, output_dir=args.output_dir, vocab_size=args.vocab_size)


if __name__ == "__main__":
    main()
