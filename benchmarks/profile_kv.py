from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from nanoforge.config import ModelConfig, load_experiment_config
from nanoforge.model.generate import GenerationConfig, generate_tokens
from nanoforge.model.transformer import NanoForgeLM


def profile_config(
    label: str,
    model_cfg: ModelConfig,
    prompt_lengths: list[int],
    gen_tokens: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict]:
    model = NanoForgeLM(model_cfg).to(device=device, dtype=dtype)
    model.eval()
    rows: list[dict] = []

    for prompt_len in prompt_lengths:
        if prompt_len + gen_tokens > model_cfg.max_seq_len and model_cfg.pos_encoding == "learned":
            continue
        x = torch.randint(0, model_cfg.vocab_size, (batch_size, prompt_len), device=device)

        for use_cache in (True, False):
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            _, _ = generate_tokens(
                model,
                x[:, : min(16, prompt_len)],
                GenerationConfig(max_new_tokens=4, do_sample=False, use_cache=use_cache),
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            _, stats = generate_tokens(
                model,
                x,
                GenerationConfig(max_new_tokens=gen_tokens, do_sample=False, use_cache=use_cache),
            )
            peak_vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            )
            kv_bytes = (
                model.allocate_kv_cache(
                    batch_size=batch_size,
                    max_seq_len=prompt_len + gen_tokens,
                    device=torch.device("cpu"),
                    dtype=dtype,
                ).memory_bytes()
                if use_cache
                else 0
            )
            rows.append(
                {
                    "config": label,
                    "n_kv_heads": model_cfg.n_kv_heads,
                    "batch_size": batch_size,
                    "prompt_len": prompt_len,
                    "gen_tokens": gen_tokens,
                    "kv_cache": use_cache,
                    "ttft_ms": round(stats["ttft_ms"], 2),
                    "decode_tok_s": round(stats["decode_tok_s"], 1),
                    "kv_cache_mb": round(kv_bytes / (1024**2), 2),
                    "peak_vram_mb": round(peak_vram_mb, 1),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile KV-Cache ON/OFF and GQA vs MHA throughput & VRAM")
    parser.add_argument("--base-config", type=str, default="configs/base_88m.yaml")
    parser.add_argument("--mha-config", type=str, default="configs/ablation_mha.yaml")
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[128, 512, 960])
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=str, default="benchmarks/reports")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    gqa_cfg = load_experiment_config(args.base_config).model
    mha_cfg = load_experiment_config(args.mha_config).model

    rows = []
    rows.extend(
        profile_config("GQA (4 KV heads)", gqa_cfg, args.prompt_lengths, args.gen_tokens, args.batch_size, device, dtype)
    )
    rows.extend(
        profile_config("MHA (12 KV heads)", mha_cfg, args.prompt_lengths, args.gen_tokens, args.batch_size, device, dtype)
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kv_profile.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = [
        f"# Inference KV-Cache & GQA vs. MHA Profile (`{device}`, `{dtype}`)",
        "",
        "| Model | Prompt Len | KV Cache | TTFT (ms) | Decode (tok/s) | KV Cache (MB) | Peak VRAM (MB) |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['config']} | {r['prompt_len']} | {'ON' if r['kv_cache'] else 'OFF'} | "
            f"{r['ttft_ms']:.2f} | {r['decode_tok_s']:.1f} | {r['kv_cache_mb']:.2f} | {r['peak_vram_mb']:.1f} |"
        )
    md_path = out_dir / "kv_profile.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[profile] Saved report to {md_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
