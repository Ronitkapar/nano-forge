# Controlled Ablation Protocol

To maximize scientific signal within a strict ~8–10 hour A100 budget, both ablations train for **300M tokens (1,145 steps)** using the **exact same 6,870-step cosine LR schedule, seed, and data permutation** as the baseline run (`base_88m.yaml`), comparing directly against the baseline's `step_001145.pt` checkpoint.

| Experiment | Config | Params | Controlled Change | Key Metrics |
| :--- | :--- | ---: | :--- | :--- |
| **Baseline (Anchor @ 300M)** | `configs/base_88m.yaml` | 88.1M | RoPE + GQA (4 KV) + SwiGLU | Val Loss, Val PPL, Decode tok/s, KV MB |
| **Ablation 1: Learned Pos** | `configs/ablation_learned_pos.yaml` | 88.9M | `pos_encoding: learned` vs `rope` | Val PPL @ T=1024 vs extrapolation @ T=1536 |
| **Ablation 2: Standard MHA** | `configs/ablation_mha.yaml` | 97.5M | `n_kv_heads: 12` vs `4` | Val PPL vs Decode tok/s & KV-Cache VRAM |

## Generating Plots & Summary Tables
```bash
python benchmarks/plot_metrics.py \
  --runs \
    base=runs/base_88m/metrics.jsonl \
    learned_pos=runs/ablation_learned_pos/metrics.jsonl \
    mha=runs/ablation_mha/metrics.jsonl
```
