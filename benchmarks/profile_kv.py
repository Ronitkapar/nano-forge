from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from nanoforge.config import ModelConfig, load_experiment_config
from nanoforge.model.generate import GenerationConfig, generate_tokens, load_model_from_checkpoint
from nanoforge.model.transformer import NanoForgeLM


def _load_or_init_model(
    checkpoint_path: str | None,
    config_path: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[NanoForgeLM, str]:
    if checkpoint_path is not None:
        model = load_model_from_checkpoint(checkpoint_path, device=device, dtype=dtype)
        return model, checkpoint_path
    cfg = load_experiment_config(config_path).model
    model = NanoForgeLM(cfg).to(device=device, dtype=dtype)
    model.eval()
    return model, config_path


def _measure_kv_cache_mb(
    model: NanoForgeLM,
    batch_size: int,
    total_seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[float, float]:
    cpu_kv = model.allocate_kv_cache(
        batch_size=batch_size,
        max_seq_len=total_seq_len,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    analytical_mb = cpu_kv.memory_bytes() / (1024**2)
    del cpu_kv

    if device.type != "cuda":
        return analytical_mb, analytical_mb

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(device)
    gpu_kv = model.allocate_kv_cache(
        batch_size=batch_size,
        max_seq_len=total_seq_len,
        device=device,
        dtype=dtype,
    )
    torch.cuda.synchronize(device)
    after = torch.cuda.memory_allocated(device)
    del gpu_kv
    torch.cuda.empty_cache()
    measured_mb = max(0.0, (after - before) / (1024**2))
    return analytical_mb, measured_mb


def profile_single_setting(
    model: NanoForgeLM,
    label: str,
    batch_size: int,
    prompt_len: int,
    gen_tokens: int,
    use_cache: bool,
    timed_runs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    model_cfg: ModelConfig = model.config
    total_seq_len = prompt_len + gen_tokens
    x = torch.randint(0, model_cfg.vocab_size, (batch_size, prompt_len), device=device)

    analytical_kv_mb, measured_kv_mb = (
        _measure_kv_cache_mb(model, batch_size, total_seq_len, device, dtype)
        if use_cache
        else (0.0, 0.0)
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    warmup_prompt = x[:, : min(32, prompt_len)]
    _, _ = generate_tokens(
        model,
        warmup_prompt,
        GenerationConfig(max_new_tokens=8, do_sample=False, use_cache=use_cache),
    )

    ttft_samples: list[float] = []
    decode_samples: list[float] = []
    peak_vram_bytes = 0

    for _ in range(max(1, timed_runs)):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        _, stats = generate_tokens(
            model,
            x,
            GenerationConfig(max_new_tokens=gen_tokens, do_sample=False, use_cache=use_cache),
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_bytes = max(peak_vram_bytes, int(torch.cuda.max_memory_allocated(device)))
        ttft_samples.append(float(stats["ttft_ms"]))
        decode_samples.append(float(stats["decode_tok_s"]))

    del x
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mean_ttft = sum(ttft_samples) / len(ttft_samples)
    mean_decode = sum(decode_samples) / len(decode_samples)
    peak_vram_mb = peak_vram_bytes / (1024**2)
    peak_vram_gb = peak_vram_bytes / (1024**3)

    return {
        "config": label,
        "n_heads": model_cfg.n_heads,
        "n_kv_heads": model_cfg.n_kv_heads,
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "gen_tokens": gen_tokens,
        "total_seq_len": total_seq_len,
        "kv_cache": use_cache,
        "ttft_ms": round(mean_ttft, 2),
        "decode_tok_s": round(mean_decode, 1),
        "analytical_kv_cache_mb": round(analytical_kv_mb, 2),
        "measured_kv_cache_mb": round(measured_kv_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }


def _summarize_kv_speedup(rows: list[dict]) -> list[dict]:
    by_len: dict[int, dict[bool, dict]] = {}
    for r in rows:
        by_len.setdefault(r["prompt_len"], {})[r["kv_cache"]] = r

    summary: list[dict] = []
    for prompt_len in sorted(by_len):
        pair = by_len[prompt_len]
        if True not in pair or False not in pair:
            continue
        on_r, off_r = pair[True], pair[False]
        speedup = on_r["decode_tok_s"] / max(off_r["decode_tok_s"], 1e-6)
        summary.append(
            {
                "prompt_len": prompt_len,
                "gen_tokens": on_r["gen_tokens"],
                "batch_size": on_r["batch_size"],
                "ttft_on_ms": on_r["ttft_ms"],
                "ttft_off_ms": off_r["ttft_ms"],
                "decode_on_tok_s": on_r["decode_tok_s"],
                "decode_off_tok_s": off_r["decode_tok_s"],
                "speedup_ratio": round(speedup, 2),
                "peak_vram_on_gb": on_r["peak_vram_gb"],
                "peak_vram_off_gb": off_r["peak_vram_gb"],
            }
        )
    return summary


def run_profile(
    base_checkpoint: str | None = None,
    mha_checkpoint: str | None = None,
    base_config: str = "configs/base_88m.yaml",
    mha_config: str = "configs/ablation_mha.yaml",
    kv_prompt_lengths: list[int] | None = None,
    kv_gen_tokens: int = 128,
    gqa_batch_size: int = 32,
    gqa_prompt_len: int = 512,
    gqa_gen_tokens: int = 512,
    timed_runs: int = 2,
    output_dir: str | Path = "benchmarks/reports",
) -> dict:
    prompt_lengths = kv_prompt_lengths or [128, 512, 1024]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    hardware = {
        "device": str(device),
        "dtype": str(dtype),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "gpu_vram_gb": (
            round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2)
            if device.type == "cuda"
            else 0.0
        ),
    }

    gqa_model, gqa_src = _load_or_init_model(base_checkpoint, base_config, device, dtype)
    kv_ablation_b1: list[dict] = []
    kv_ablation_b8: list[dict] = []
    gqa_vs_mha: list[dict] = []

    try:
        for bsz, target_list in ((1, kv_ablation_b1), (8, kv_ablation_b8)):
            for plen in prompt_lengths:
                for use_cache in (True, False):
                    target_list.append(
                        profile_single_setting(
                            gqa_model,
                            label="GQA-4 (base_88m)",
                            batch_size=bsz,
                            prompt_len=plen,
                            gen_tokens=kv_gen_tokens,
                            use_cache=use_cache,
                            timed_runs=timed_runs,
                            device=device,
                            dtype=dtype,
                        )
                    )

        gqa_row = profile_single_setting(
            gqa_model,
            label="GQA-4 (base_88m)",
            batch_size=gqa_batch_size,
            prompt_len=gqa_prompt_len,
            gen_tokens=gqa_gen_tokens,
            use_cache=True,
            timed_runs=timed_runs,
            device=device,
            dtype=dtype,
        )
        gqa_row["source"] = gqa_src
        gqa_vs_mha.append(gqa_row)
    finally:
        del gqa_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mha_model, mha_src = _load_or_init_model(mha_checkpoint, mha_config, device, dtype)
    try:
        mha_row = profile_single_setting(
            mha_model,
            label="MHA-12 (ablation_mha)",
            batch_size=gqa_batch_size,
            prompt_len=gqa_prompt_len,
            gen_tokens=gqa_gen_tokens,
            use_cache=True,
            timed_runs=timed_runs,
            device=device,
            dtype=dtype,
        )
        mha_row["source"] = mha_src
        gqa_vs_mha.append(mha_row)
    finally:
        del mha_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gqa_r, mha_r = gqa_vs_mha[0], gqa_vs_mha[1]
    kv_ratio = mha_r["analytical_kv_cache_mb"] / max(gqa_r["analytical_kv_cache_mb"], 1e-6)
    kv_savings_pct = (
        100.0
        * (mha_r["analytical_kv_cache_mb"] - gqa_r["analytical_kv_cache_mb"])
        / max(mha_r["analytical_kv_cache_mb"], 1e-6)
    )
    gqa_vs_mha_summary = {
        "batch_size": gqa_batch_size,
        "prompt_len": gqa_prompt_len,
        "gen_tokens": gqa_gen_tokens,
        "total_seq_len": gqa_prompt_len + gqa_gen_tokens,
        "gqa_kv_cache_mb": gqa_r["analytical_kv_cache_mb"],
        "mha_kv_cache_mb": mha_r["analytical_kv_cache_mb"],
        "gqa_measured_kv_mb": gqa_r["measured_kv_cache_mb"],
        "mha_measured_kv_mb": mha_r["measured_kv_cache_mb"],
        "kv_cache_savings_ratio": round(kv_ratio, 2),
        "kv_cache_savings_pct": round(kv_savings_pct, 2),
        "gqa_decode_tok_s": gqa_r["decode_tok_s"],
        "mha_decode_tok_s": mha_r["decode_tok_s"],
        "gqa_peak_vram_gb": gqa_r["peak_vram_gb"],
        "mha_peak_vram_gb": mha_r["peak_vram_gb"],
    }

    report = {
        "hardware": hardware,
        "kv_cache_ablation_b1": kv_ablation_b1,
        "kv_cache_speedup_summary_b1": _summarize_kv_speedup(kv_ablation_b1),
        "kv_cache_ablation_b8": kv_ablation_b8,
        "kv_cache_speedup_summary_b8": _summarize_kv_speedup(kv_ablation_b8),
        "gqa_vs_mha": gqa_vs_mha,
        "gqa_vs_mha_summary": gqa_vs_mha_summary,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "profile_kv.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# Inference & KV-Cache Profile (`{hardware['gpu_name']}`, `{hardware['dtype']}`)",
        "",
        "## 1. KV-Cache ON vs. OFF (`base_88m` GQA-4, `B=1`, `gen_tokens=128`)",
        "",
        "| Prompt Len | KV ON TTFT (ms) | KV OFF TTFT (ms) | KV ON Decode (tok/s) | KV OFF Decode (tok/s) | Speedup | Peak VRAM ON (GB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["kv_cache_speedup_summary_b1"]:
        md_lines.append(
            f"| {s['prompt_len']} | {s['ttft_on_ms']:.2f} | {s['ttft_off_ms']:.2f} | "
            f"{s['decode_on_tok_s']:.1f} | {s['decode_off_tok_s']:.1f} | "
            f"{s['speedup_ratio']:.2f}x | {s['peak_vram_on_gb']:.3f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. KV-Cache ON vs. OFF (`base_88m` GQA-4, `B=8`, `gen_tokens=128`)",
            "",
            "| Prompt Len | KV ON TTFT (ms) | KV OFF TTFT (ms) | KV ON Decode (tok/s) | KV OFF Decode (tok/s) | Speedup | Peak VRAM ON (GB) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in report["kv_cache_speedup_summary_b8"]:
        md_lines.append(
            f"| {s['prompt_len']} | {s['ttft_on_ms']:.2f} | {s['ttft_off_ms']:.2f} | "
            f"{s['decode_on_tok_s']:.1f} | {s['decode_off_tok_s']:.1f} | "
            f"{s['speedup_ratio']:.2f}x | {s['peak_vram_on_gb']:.3f} |"
        )

    md_lines.extend(
        [
            "",
            f"## 3. GQA-4 vs. MHA-12 (`B={gqa_batch_size}`, `prompt={gqa_prompt_len}`, `gen={gqa_gen_tokens}`, `total_seq_len={gqa_prompt_len + gqa_gen_tokens}`)",
            "",
            "| Model | KV Heads | TTFT (ms) | Decode (tok/s) | Analytical KV (MB) | Measured KV (MB) | Peak VRAM (GB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in gqa_vs_mha:
        md_lines.append(
            f"| {r['config']} | {r['n_kv_heads']} | {r['ttft_ms']:.2f} | "
            f"{r['decode_tok_s']:.1f} | {r['analytical_kv_cache_mb']:.2f} | "
            f"{r['measured_kv_cache_mb']:.2f} | {r['peak_vram_gb']:.3f} |"
        )
    md_lines.append(
        f"\nKV-cache memory reduction: **{gqa_vs_mha_summary['kv_cache_savings_ratio']:.2f}x** "
        f"(**{gqa_vs_mha_summary['kv_cache_savings_pct']:.1f}%** savings)."
    )

    md_path = out_dir / "profile_kv.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[profile] Saved report to {md_path}")
    print("\n".join(md_lines))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile KV-Cache ON/OFF and GQA vs MHA throughput & VRAM"
    )
    parser.add_argument("--base-checkpoint", type=str, default=None)
    parser.add_argument("--mha-checkpoint", type=str, default=None)
    parser.add_argument("--base-config", type=str, default="configs/base_88m.yaml")
    parser.add_argument("--mha-config", type=str, default="configs/ablation_mha.yaml")
    parser.add_argument("--kv-prompt-lengths", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--kv-gen-tokens", type=int, default=128)
    parser.add_argument("--gqa-batch-size", type=int, default=32)
    parser.add_argument("--gqa-prompt-len", type=int, default=512)
    parser.add_argument("--gqa-gen-tokens", type=int, default=512)
    parser.add_argument("--timed-runs", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="benchmarks/reports")
    args = parser.parse_args()

    run_profile(
        base_checkpoint=args.base_checkpoint,
        mha_checkpoint=args.mha_checkpoint,
        base_config=args.base_config,
        mha_config=args.mha_config,
        kv_prompt_lengths=args.kv_prompt_lengths,
        kv_gen_tokens=args.kv_gen_tokens,
        gqa_batch_size=args.gqa_batch_size,
        gqa_prompt_len=args.gqa_prompt_len,
        gqa_gen_tokens=args.gqa_gen_tokens,
        timed_runs=args.timed_runs,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
