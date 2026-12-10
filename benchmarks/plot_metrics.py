from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot train/val loss & perplexity curves across runs")
    parser.add_argument(
        "--runs",
        type=str,
        nargs="+",
        required=True,
        help="Pairs of label=path/to/metrics.jsonl",
    )
    parser.add_argument("--output-dir", type=str, default="benchmarks/reports")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    summary_rows: list[str] = [
        "# Training & Ablation Metrics Summary",
        "",
        "| Run | Final Step | Tokens (M) | Final Train Loss | Best Val Loss | Best Val PPL | Avg Tok/s | Peak VRAM (GB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for spec in args.runs:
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
    fig.savefig(chart_path, dpi=180)
    plt.close(fig)

    md_path = out_dir / "ablation_summary.md"
    md_path.write_text("\n".join(summary_rows) + "\n", encoding="utf-8")
    print(f"[plot] Saved chart -> {chart_path}")
    print(f"[plot] Saved summary -> {md_path}")


if __name__ == "__main__":
    main()
