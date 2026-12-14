from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_jsonl(path: Path) -> tuple[list[dict], list[dict]]:
    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("type") == "train":
                train_rows.append(row)
            elif row.get("type") == "eval":
                eval_rows.append(row)
    return train_rows, eval_rows


def _plot_runs_legacy(runs: list[str], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    summary_rows: list[str] = [
        "# Training & Ablation Metrics Summary",
        "",
        "| Run | Final Step | Tokens (M) | Final Train Loss | Best Val Loss | Best Val PPL | Avg Tok/s | Peak VRAM (GB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for spec in runs:
        label, _, path_str = spec.partition("=")
        if not path_str:
            raise ValueError(f"Expected label=path/to/metrics.jsonl, got: {spec}")
        train_rows, eval_rows = load_jsonl(Path(path_str))

        if train_rows:
            x_toks = [r["tokens_seen"] / 1e6 for r in train_rows]
            y_loss = [r["train_loss"] for r in train_rows]
            axes[0].plot(x_toks, y_loss, label=f"{label} (train)", alpha=0.85)

        if eval_rows:
            ex_toks = [r["tokens_seen"] / 1e6 for r in eval_rows]
            ey_ppl = [r["val_ppl"] for r in eval_rows]
            axes[1].plot(ex_toks, ey_ppl, marker="o", label=f"{label} (val ppl)")

        last_tr = train_rows[-1] if train_rows else {}
        best_ev = min(eval_rows, key=lambda r: r["val_loss"]) if eval_rows else {}
        avg_tok_s = (
            sum(r.get("tokens_per_sec", 0.0) for r in train_rows) / max(len(train_rows), 1)
            if train_rows
            else 0.0
        )
        peak_vram = max((r.get("peak_vram_gb", 0.0) for r in train_rows), default=0.0)
        summary_rows.append(
            f"| {label} | {last_tr.get('step', '-')} | {last_tr.get('tokens_seen', 0)/1e6:.1f} | "
            f"{last_tr.get('train_loss', float('nan')):.4f} | "
            f"{best_ev.get('val_loss', float('nan')):.4f} | "
            f"{best_ev.get('val_ppl', float('nan')):.2f} | "
            f"{avg_tok_s:,.0f} | {peak_vram:.2f} |"
        )

    axes[0].set_title("Pretraining Loss vs. Tokens Seen")
    axes[0].set_xlabel("Tokens Seen (Millions)")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Perplexity vs. Tokens Seen")
    axes[1].set_xlabel("Tokens Seen (Millions)")
    axes[1].set_ylabel("Perplexity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    chart_path = out_dir / "loss_and_ppl_curves.png"
    fig.savefig(chart_path, dpi=200)
    plt.close(fig)

    md_path = out_dir / "ablation_summary.md"
    md_path.write_text("\n".join(summary_rows) + "\n", encoding="utf-8")
    print(f"[plot] Saved chart -> {chart_path}")
    print(f"[plot] Saved summary -> {md_path}")


def plot_pretrain_base(base_metrics_path: Path, out_dir: Path) -> Path:
    train_rows, eval_rows = load_jsonl(base_metrics_path)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    if train_rows:
        tx = [r["tokens_seen"] / 1e9 for r in train_rows]
        ty = [r["train_loss"] for r in train_rows]
        axes[0].plot(tx, ty, color="#2563eb", alpha=0.7, linewidth=1.3, label="Train Loss")
    if eval_rows:
        ex = [r["tokens_seen"] / 1e9 for r in eval_rows]
        el = [r["val_loss"] for r in eval_rows]
        ep = [r["val_ppl"] for r in eval_rows]
        axes[0].plot(ex, el, color="#dc2626", marker="o", markersize=4, linewidth=1.8, label="Val Loss")
        axes[1].plot(ex, ep, color="#0f766e", marker="o", markersize=4, linewidth=1.8, label="Val PPL")
        best_ev = min(eval_rows, key=lambda r: r["val_loss"])
        bx = best_ev["tokens_seen"] / 1e9
        bp = best_ev["val_ppl"]
        axes[1].annotate(
            f"Best: {bp:.2f} @ {bx:.2f}B",
            xy=(bx, bp),
            xytext=(max(0.1, bx - 0.55), bp * 1.15),
            arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.2},
            fontsize=9,
            fontweight="bold",
            color="#0f766e",
        )

    for m_tok, m_lbl in ((0.30, "300M"), (0.90, "900M"), (1.80, "1.8B")):
        for ax in axes:
            ax.axvline(m_tok, color="#6b7280", linestyle="--", linewidth=0.9, alpha=0.6)
        axes[0].text(m_tok, axes[0].get_ylim()[1], f" {m_lbl}", va="top", fontsize=8, color="#4b5563")

    axes[0].set_title("nano-forge-88m Pretraining: Train & Validation Loss")
    axes[0].set_xlabel("Tokens Seen (Billions)")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("nano-forge-88m Pretraining: Validation Perplexity")
    axes[1].set_xlabel("Tokens Seen (Billions)")
    axes[1].set_ylabel("Validation Perplexity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path = out_dir / "pretrain_base_88m.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[plot] Saved -> {out_path}")
    return out_path


def plot_ablation_300m(
    base_metrics_path: Path,
    learned_pos_path: Path,
    mha_path: Path,
    out_dir: Path,
    max_tokens_m: float = 305.0,
) -> Path:
    specs = [
        ("Base 88M (RoPE + GQA-4)", base_metrics_path, "#2563eb"),
        ("Ablation 1 (Learned Pos + GQA-4)", learned_pos_path, "#d97706"),
        ("Ablation 2 (RoPE + MHA-12)", mha_path, "#059669"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for label, path, color in specs:
        train_rows, eval_rows = load_jsonl(path)
        tr_sub = [r for r in train_rows if (r["tokens_seen"] / 1e6) <= max_tokens_m]
        ev_sub = [r for r in eval_rows if (r["tokens_seen"] / 1e6) <= max_tokens_m]
        if tr_sub:
            axes[0].plot(
                [r["tokens_seen"] / 1e6 for r in tr_sub],
                [r["train_loss"] for r in tr_sub],
                color=color,
                linewidth=1.6,
                alpha=0.9,
                label=label,
            )
        if ev_sub:
            ex = [r["tokens_seen"] / 1e6 for r in ev_sub]
            ep = [r["val_ppl"] for r in ev_sub]
            axes[1].plot(ex, ep, color=color, marker="o", markersize=4.5, linewidth=1.8, label=label)
            axes[1].annotate(
                f"{ep[-1]:.2f}",
                xy=(ex[-1], ep[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

    axes[0].set_title("3-Way Controlled Ablation (0 -> 300M Tokens): Train Loss")
    axes[0].set_xlabel("Tokens Seen (Millions)")
    axes[0].set_ylabel("Train Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("3-Way Controlled Ablation (0 -> 300M Tokens): Val Perplexity")
    axes[1].set_xlabel("Tokens Seen (Millions)")
    axes[1].set_ylabel("Validation Perplexity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path = out_dir / "ablation_300m_comparison.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[plot] Saved -> {out_path}")
    return out_path


def plot_sft_loss(sft_metrics_path: Path, out_dir: Path) -> Path:
    train_rows, eval_rows = load_jsonl(sft_metrics_path)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    if train_rows:
        axes[0].plot(
            [r["epoch"] for r in train_rows],
            [r["train_loss"] for r in train_rows],
            color="#7c3aed",
            alpha=0.7,
            linewidth=1.4,
            label="SFT Train Loss",
        )
    if eval_rows:
        ex = [r["epoch"] for r in eval_rows]
        el = [r["val_loss"] for r in eval_rows]
        ep = [r["val_ppl"] for r in eval_rows]
        axes[0].plot(ex, el, color="#dc2626", marker="o", markersize=5, linewidth=1.8, label="SFT Val Loss")
        axes[1].plot(ex, ep, color="#0f766e", marker="o", markersize=5, linewidth=1.8, label="SFT Val PPL")
        best_ev = min(eval_rows, key=lambda r: r["val_loss"])
        axes[1].annotate(
            f"Best: {best_ev['val_ppl']:.2f} (ep {best_ev['epoch']:.2f})",
            xy=(best_ev["epoch"], best_ev["val_ppl"]),
            xytext=(max(0.1, best_ev["epoch"] - 0.8), best_ev["val_ppl"] + 0.6),
            arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.2},
            fontsize=9,
            fontweight="bold",
            color="#0f766e",
        )

    axes[0].set_title("Python SFT (2 Epochs): Train & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss (Response-Only)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Python SFT (2 Epochs): Validation Perplexity")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Perplexity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path = out_dir / "sft_python_loss.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[plot] Saved -> {out_path}")
    return out_path


def plot_inference_profile(profile_json_path: Path, out_dir: Path) -> Path:
    data = json.loads(profile_json_path.read_text(encoding="utf-8"))
    summary_kv = data.get("kv_cache_speedup_summary_b8") or data.get("kv_cache_speedup_summary_b1", [])
    gqa_rows = data.get("gqa_vs_mha", [])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    if summary_kv:
        labels = [str(r["prompt_len"]) for r in summary_kv]
        on_vals = [r["decode_on_tok_s"] for r in summary_kv]
        off_vals = [r["decode_off_tok_s"] for r in summary_kv]
        x = list(range(len(labels)))
        w = 0.36
        b1 = axes[0].bar([i - w / 2 for i in x], on_vals, width=w, color="#2563eb", label="KV Cache ON")
        axes[0].bar([i + w / 2 for i in x], off_vals, width=w, color="#9ca3af", label="KV Cache OFF")
        for bar, r in zip(b1, summary_kv):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{r['speedup_ratio']:.2f}x",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1d4ed8",
            )
        bsz = summary_kv[0].get("batch_size", 1)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels)
        axes[0].set_title(f"KV-Cache Decode Throughput (B={bsz})")
        axes[0].set_xlabel("Prompt Length (Tokens)")
        axes[0].set_ylabel("Decode Throughput (tok/s)")
        axes[0].grid(True, axis="y", alpha=0.3)
        axes[0].legend()

    if len(gqa_rows) >= 2:
        g_labels = [r["config"] for r in gqa_rows]
        kv_mbs = [r["analytical_kv_cache_mb"] for r in gqa_rows]
        tok_s = [r["decode_tok_s"] for r in gqa_rows]
        x2 = list(range(len(g_labels)))
        bars = axes[1].bar(x2, kv_mbs, width=0.45, color=["#059669", "#dc2626"])
        for bar, mb, tps in zip(bars, kv_mbs, tok_s):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{mb:.0f} MB\n({tps:,.0f} tok/s)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(g_labels)
        bsz = gqa_rows[0]["batch_size"]
        tlen = gqa_rows[0]["total_seq_len"]
        axes[1].set_title(f"GQA-4 vs. MHA-12 KV-Cache Memory (B={bsz}, T={tlen})")
        axes[1].set_ylabel("KV-Cache Memory (MB)")
        axes[1].set_ylim(0, max(kv_mbs) * 1.25 if max(kv_mbs) > 0 else 1.0)
        axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "inference_kv_gqa_profile.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[plot] Saved -> {out_path}")
    return out_path


def plot_eval_base_vs_sft(eval_base_path: Path, eval_sft_path: Path, out_dir: Path) -> Path:
    base = json.loads(eval_base_path.read_text(encoding="utf-8"))
    sft = json.loads(eval_sft_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    metrics = ["AST Valid (%)", "pass@1 (%)", "pass@5 (%)"]
    base_vals = [base["ast_valid_pct"], base["pass_at_1_pct"], base["pass_at_5_pct"]]
    sft_vals = [sft["ast_valid_pct"], sft["pass_at_1_pct"], sft["pass_at_5_pct"]]
    x = list(range(len(metrics)))
    w = 0.35
    b1 = axes[0].bar([i - w / 2 for i in x], base_vals, width=w, color="#6b7280", label="Base (1.8B)")
    b2 = axes[0].bar([i + w / 2 for i in x], sft_vals, width=w, color="#2563eb", label="SFT (2-ep)")
    for bars in (b1, b2):
        for bar in bars:
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].set_ylim(0, 108)
    axes[0].set_title("50-Task Python Benchmark: Base vs. SFT")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    cats = ["pass", "syntax_error", "wrong_logic", "runtime_error", "timeout"]
    cat_labels = ["Pass", "Syntax", "Wrong Logic", "Runtime", "Timeout"]
    bfm = [base["failure_modes"].get(c, 0) for c in cats]
    sfm = [sft["failure_modes"].get(c, 0) for c in cats]
    x2 = list(range(len(cats)))
    fb1 = axes[1].bar([i - w / 2 for i in x2], bfm, width=w, color="#6b7280", label="Base (1.8B)")
    fb2 = axes[1].bar([i + w / 2 for i in x2], sfm, width=w, color="#2563eb", label="SFT (2-ep)")
    for bars in (fb1, fb2):
        for bar in bars:
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(bar.get_height())}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cat_labels)
    axes[1].set_title("Greedy pass@1 Outcome Breakdown (50 Tasks)")
    axes[1].set_ylabel("Task Count")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path = out_dir / "eval_base_vs_sft.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[plot] Saved -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot nano-forge training, ablation, and benchmark charts")
    parser.add_argument(
        "--runs",
        type=str,
        nargs="+",
        default=None,
        help="Pairs of label=path/to/metrics.jsonl for combined comparison chart",
    )
    parser.add_argument("--base-metrics", type=str, default=None)
    parser.add_argument("--learned-pos-metrics", type=str, default=None)
    parser.add_argument("--mha-metrics", type=str, default=None)
    parser.add_argument("--sft-metrics", type=str, default=None)
    parser.add_argument("--profile-kv", type=str, default=None)
    parser.add_argument("--eval-base", type=str, default=None)
    parser.add_argument("--eval-sft", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="benchmarks/reports")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ran_any = False
    if args.runs:
        _plot_runs_legacy(args.runs, out_dir)
        ran_any = True
    if args.base_metrics:
        plot_pretrain_base(Path(args.base_metrics), out_dir)
        ran_any = True
    if args.base_metrics and args.learned_pos_metrics and args.mha_metrics:
        plot_ablation_300m(
            Path(args.base_metrics),
            Path(args.learned_pos_metrics),
            Path(args.mha_metrics),
            out_dir,
        )
        ran_any = True
    if args.sft_metrics:
        plot_sft_loss(Path(args.sft_metrics), out_dir)
        ran_any = True
    if args.profile_kv:
        plot_inference_profile(Path(args.profile_kv), out_dir)
        ran_any = True
    if args.eval_base and args.eval_sft:
        plot_eval_base_vs_sft(Path(args.eval_base), Path(args.eval_sft), out_dir)
        ran_any = True

    if not ran_any:
        parser.error("Provide --runs or at least one portfolio chart input flag.")


if __name__ == "__main__":
    main()
