from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from nanoforge.data.dataset import ShardedMemmapDataset
from nanoforge.model.generate import load_model_from_checkpoint
from nanoforge.tokenizer import load_tokenizer
from nanoforge.train.utils import resolve_amp_context


def build_token_byte_lengths(tokenizer, vocab_size: int) -> torch.Tensor:
    """Map each token ID to its exact UTF-8 byte length (0 for special tokens)."""
    lengths = torch.zeros(vocab_size, dtype=torch.int64)
    id_to_special = getattr(tokenizer, "id_to_special", {})
    id_to_token = getattr(tokenizer, "id_to_token", {})
    for tid in range(vocab_size):
        if tid in id_to_special:
            lengths[tid] = 0
        else:
            tok_str = id_to_token.get(tid, "")
            lengths[tid] = len(tok_str)
    return lengths


@torch.no_grad()
def evaluate_checkpoint_ppl_bpb(
    label: str,
    checkpoint_path: str,
    data_dir: str | Path,
    token_byte_lengths: torch.Tensor,
    seq_lengths: list[int],
    target_tokens: int = 6_553_600,
    batch_size_1024: int = 32,
    batch_size_extrap: int = 16,
    device: torch.device | None = None,
) -> list[dict]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_name = "bfloat16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    amp_ctx, eff_dtype, _ = resolve_amp_context(dtype_name, device)

    model = load_model_from_checkpoint(checkpoint_path, device=device, dtype=eff_dtype)
    byte_lens_dev = token_byte_lengths.to(device=device)
    rows: list[dict] = []

    try:
        for seq_len in seq_lengths:
            if model.config.pos_encoding == "learned" and seq_len > model.config.max_seq_len:
                reason = (
                    f"Sequence length {seq_len} exceeds learned pos_emb limit "
                    f"({model.config.max_seq_len})"
                )
                try:
                    dummy = torch.zeros((1, seq_len), dtype=torch.long, device=device)
                    with amp_ctx:
                        model(dummy)
                except ValueError as exc:
                    reason = str(exc)
                rows.append(
                    {
                        "label": label,
                        "checkpoint": checkpoint_path,
                        "pos_encoding": model.config.pos_encoding,
                        "n_kv_heads": model.config.n_kv_heads,
                        "max_seq_len": model.config.max_seq_len,
                        "seq_len": seq_len,
                        "status": "unsupported",
                        "reason": reason,
                    }
                )
                continue

            bsz = batch_size_1024 if seq_len <= model.config.max_seq_len else batch_size_extrap
            ds = ShardedMemmapDataset(data_dir=data_dir, split="val", seq_len=seq_len)
            loader = DataLoader(ds, batch_size=bsz, shuffle=False, drop_last=True, num_workers=0)
            max_batches = max(1, min(len(loader), target_tokens // (bsz * seq_len)))

            total_nll_nats = 0.0
            total_tokens = 0
            total_utf8_bytes = 0
            prefix_nll_nats = 0.0
            prefix_tokens = 0
            extrap_nll_nats = 0.0
            extrap_tokens = 0
            is_extrap = seq_len > model.config.max_seq_len
            split_idx = model.config.max_seq_len

            for batch_idx, (x, y) in enumerate(loader):
                if batch_idx >= max_batches:
                    break
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with amp_ctx:
                    logits, _ = model(x)
                per_tok_nll = F.cross_entropy(
                    logits.view(-1, logits.size(-1)).float(),
                    y.view(-1),
                    reduction="none",
                ).view(bsz, seq_len)

                total_nll_nats += float(per_tok_nll.sum(dtype=torch.float64).item())
                total_tokens += bsz * seq_len
                total_utf8_bytes += int(byte_lens_dev[y].sum(dtype=torch.int64).item())

                if is_extrap:
                    prefix_nll_nats += float(
                        per_tok_nll[:, :split_idx].sum(dtype=torch.float64).item()
                    )
                    prefix_tokens += bsz * split_idx
                    extrap_nll_nats += float(
                        per_tok_nll[:, split_idx:].sum(dtype=torch.float64).item()
                    )
                    extrap_tokens += bsz * (seq_len - split_idx)

            mean_loss = total_nll_nats / max(total_tokens, 1)
            val_ppl = math.exp(min(mean_loss, 20.0))
            bytes_per_token = total_utf8_bytes / max(total_tokens, 1)
            val_bpb = (total_nll_nats / math.log(2.0)) / max(total_utf8_bytes, 1)

            rec: dict = {
                "label": label,
                "checkpoint": checkpoint_path,
                "pos_encoding": model.config.pos_encoding,
                "n_kv_heads": model.config.n_kv_heads,
                "max_seq_len": model.config.max_seq_len,
                "seq_len": seq_len,
                "status": "ok",
                "batches_evaluated": min(max_batches, len(loader)),
                "tokens_evaluated": total_tokens,
                "utf8_bytes_evaluated": total_utf8_bytes,
                "bytes_per_token": round(bytes_per_token, 4),
                "val_loss": round(mean_loss, 5),
                "val_ppl": round(val_ppl, 3),
                "val_bpb": round(val_bpb, 5),
            }
            if is_extrap and prefix_tokens > 0 and extrap_tokens > 0:
                p_loss = prefix_nll_nats / prefix_tokens
                e_loss = extrap_nll_nats / extrap_tokens
                rec["prefix_0_1024_loss"] = round(p_loss, 5)
                rec["prefix_0_1024_ppl"] = round(math.exp(min(p_loss, 20.0)), 3)
                rec["extrap_1024_end_loss"] = round(e_loss, 5)
                rec["extrap_1024_end_ppl"] = round(math.exp(min(e_loss, 20.0)), 3)
            rows.append(rec)
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate held-out val_000.bin PPL, BPB, and RoPE length extrapolation"
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        required=True,
        help="Pairs of label=path/to/checkpoint.pt",
    )
    parser.add_argument("--data-dir", type=str, default="artifacts/shards")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[1024, 1536])
    parser.add_argument("--target-tokens", type=int, default=6_553_600)
    parser.add_argument("--batch-size-1024", type=int, default=32)
    parser.add_argument("--batch-size-extrap", type=int, default=16)
    parser.add_argument("--output-dir", type=str, default="benchmarks/reports")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer_dir, prefer_fast=False)
    token_byte_lengths = build_token_byte_lengths(tokenizer, tokenizer.vocab_size)

    all_rows: list[dict] = []
    for spec in args.checkpoints:
        label, _, ckpt_path = spec.partition("=")
        if not ckpt_path:
            raise ValueError(f"Expected label=path/to/checkpoint.pt, got: {spec}")
        all_rows.extend(
            evaluate_checkpoint_ppl_bpb(
                label=label,
                checkpoint_path=ckpt_path,
                data_dir=args.data_dir,
                token_byte_lengths=token_byte_lengths,
                seq_lengths=args.seq_lengths,
                target_tokens=args.target_tokens,
                batch_size_1024=args.batch_size_1024,
                batch_size_extrap=args.batch_size_extrap,
                device=device,
            )
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_ppl_bpb.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    md_lines = [
        "# Held-Out Validation PPL, BPB & RoPE Length Extrapolation (`val_000.bin`)",
        "",
        "| Checkpoint | Pos Enc | Seq Len | Status | Val Loss | Val PPL | Val BPB | Bytes/Tok | Tokens Eval |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in all_rows:
        if r["status"] == "ok":
            md_lines.append(
                f"| `{r['label']}` | {r['pos_encoding']} | {r['seq_len']} | ok | "
                f"{r['val_loss']:.4f} | {r['val_ppl']:.2f} | {r['val_bpb']:.4f} | "
                f"{r['bytes_per_token']:.3f} | {r['tokens_evaluated']:,} |"
            )
        else:
            md_lines.append(
                f"| `{r['label']}` | {r['pos_encoding']} | {r['seq_len']} | unsupported | "
                f"- | - | - | - | - |"
            )

    extrap_rows = [r for r in all_rows if "extrap_1024_end_ppl" in r]
    if extrap_rows:
        md_lines.extend(
            [
                "",
                "## RoPE Extrapolation Breakdown (`[0:1024]` vs `[1024:end]`)",
                "",
                "| Checkpoint | Seq Len | Prefix `[0:1024]` PPL | Extrap `[1024:end]` PPL | Full Seq PPL |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in extrap_rows:
            md_lines.append(
                f"| `{r['label']}` | {r['seq_len']} | {r['prefix_0_1024_ppl']:.2f} | "
                f"{r['extrap_1024_end_ppl']:.2f} | {r['val_ppl']:.2f} |"
            )

    md_path = out_dir / "eval_ppl_bpb.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[eval-ppl] Saved report to {md_path}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
