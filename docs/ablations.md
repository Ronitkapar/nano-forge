# Controlled Ablation Results & Analysis

To isolate architectural choices under a strict compute budget, both ablations trained for **300M tokens (`1,145` steps)** using the **identical `6,870`-step cosine LR schedule (`6e-4 -> 6e-5`, 350 warmup), seed (`42`), batch size (`262,144` tok/step), and data permutation** as the `base_88m` run, comparing directly at step `1,145` (`300,154,880` tokens seen).

---

## 1. 3-Way Controlled Ablation @ 300M Tokens (`T=1024`, `val_000.bin`)

| Experiment | Config | Total Params | Final Train Loss | Val Loss (`T=1024`) | Val PPL (`T=1024`) | Val BPB (`T=1024`) | Mean Train Tok/s | Peak Train VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base 88M (RoPE + GQA-4)** | `configs/base_88m.yaml` | 88,099,584 | 2.339* | 2.3434 | 10.42 | 0.8933 | 241,399 | 15.64 GB |
| **Ablation 1 (Learned Pos + GQA-4)** | `configs/ablation_learned_pos.yaml` | 88,886,016 | 2.4158 | 2.4293 | 11.35 | 0.9260 | **242,484** | **14.82 GB** |
| **Ablation 2 (RoPE + MHA-12)** | `configs/ablation_mha.yaml` | 97,536,768 | **2.3259** | **2.3366** | **10.35** | **0.8907** | 224,710 | 15.48 GB |

*\*Base 88M ran full 6,870 steps (1.80B tokens, reaching final train loss `1.8547`, val loss `1.8540`, val PPL `6.39`, val BPB `0.7068`); step-1,145 eval checkpoint was saved on-the-fly for exact 300M comparison (`eval_ppl_bpb.py` confirms `val_loss=2.34342`, `val_ppl=10.417` on 6,553,600 holdout tokens).*

![3-Way 300M Ablation Comparison](../benchmarks/reports/ablation_300m_comparison.png)

---

## 2. RoPE Length Extrapolation (`T=1024` vs. `T=1536` on `val_000.bin`)

Evaluated via `benchmarks/eval_ppl_bpb.py` (`6.55M` tokens at `T=1024`, `6.54M` tokens at `T=1536`, `bfloat16`):

| Checkpoint | Pos Enc | `T=1024` Val PPL | `T=1536` Full PPL | Prefix `[0:1024]` PPL | Extrap `[1024:1536]` PPL | `T=1536` Val BPB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `ablation_learned_pos` (300M) | `learned` | 11.35 | **unsupported** (`ValueError`) | - | - | - |
| `base_88m` (300M) | `rope` | 10.42 | 11.43 | 10.39 | 13.82 | 0.9289 |
| `ablation_mha` (300M) | `rope` | 10.35 | 11.36 | 10.32 | 13.77 | 0.9267 |
| `base_88m` (1.80B) | `rope` | **6.39** | **7.97** | **6.38** | **12.44** | **0.7915** |
| `sft_python` (2-epoch SFT) | `rope` | 7.02 | 8.92 | 7.01 | 14.45 | 0.8345 |

### Key Findings
1. **RoPE beats Learned Absolute Embeddings in-context and out-of-context:** Even strictly within `T=1024`, RoPE improves validation perplexity by **-0.93 PPL** (`10.42` vs `11.35`) and **-0.0327 BPB** (`0.8933` vs `0.9260`) while saving `786,432` embedding parameters. Beyond `T=1024`, `learned` positional embeddings hard-fail (`ValueError: Sequence length 1536 exceeds learned pos_emb limit (1024)`), whereas unscaled RoPE (`theta=10,000`, precomputed to `2048`) runs natively at `T=1536` with only modest perplexity degradation on positions `[1024:1536]` (`12.44` vs `6.38` on the 1.8B checkpoint).
2. **GQA-4 vs. MHA-12 quality-vs-memory trade-off:** Full MHA (`12` KV heads, `+9.44M` parameters, `-6.9%` training tok/s) lowers 300M validation PPL by just **-0.07** (`10.35` vs `10.42`, `-0.0026 BPB`), while tripling inference KV-cache VRAM from **384.00 MB -> 1,152.00 MB** (`+768 MB` at `B=32, T=1024`). GQA-4 is unambiguously the right Pareto choice for serving memory efficiency.
3. **SFT alignment tax on generic holdout PPL:** Two epochs of Python instruction fine-tuning shifts generic pretraining `val_000.bin` PPL from `6.39 -> 7.02` (`+0.0360 BPB`), an expected specialization trade-off that buys **6× higher Python `pass@1`** (`2% -> 12%`) and **94%** AST validity.
