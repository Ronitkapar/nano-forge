# nano-forge

A from-scratch, reproducible PyTorch implementation of an **88.1M-parameter decoder-only Transformer** (`RoPE`, `GQA`, `SwiGLU`, `RMSNorm`, weight tying, explicit preallocated KV-cache) and a **16,384-vocab Byte-Level BPE tokenizer**, pretrained on **1.80B tokens** of Python code + educational text, evaluated via **2 controlled 300M-token ablations**, supervised fine-tuned (**SFT**) on AST-verified Python instructions, and benchmarked end-to-end on NVIDIA **A100-SXM4-40GB** inside **36.22 / 75.00 Colab Pro Compute Units** (under half the 75 CU cap).

---

## Web Playground Demo

Live SSE streaming inference on CPU (`bfloat16`, lean `169 MB` checkpoint) showing preset execution, real-time token throughput/TTFT telemetry, `ast.parse()` verification, and the interactive Model Card drawer:

![nano-forge Web Playground Demo](docs/assets/playground_demo.gif)

[Watch full-resolution MP4 (`1440×900`)](docs/assets/playground_demo.mp4) · [Jump to local run instructions](#run-locally-web-playground--inference-server)

---

## Architecture & Training Spec

| Component | Specification |
| :--- | :--- |
| **Model (`nano-forge-88m`)** | `88,099,584` total params (`75,516,672` non-embedding, `12,582,912` tied embeddings) |
| **Backbone** | `L=12`, `d_model=768`, `n_heads=12`, `n_kv_heads=4` (GQA 3:1), `d_ff=2048` (SwiGLU), RMSNorm (`float32` variance), RoPE (`theta=10,000`), `max_seq_len=1024` |
| **Tokenizer** | From-scratch Byte-Level BPE (`V=16,384`, 8 special tokens, Python indentation-preserving regex, lossless UTF-8 round-trip, `3.785 bytes/token` on holdout) |
| **Pretraining Mix** | `1.80B` train tokens (`70% codeparrot/codeparrot-clean` + `30% HuggingFaceFW/fineweb-edu`) + `20M` strict holdout `val_000.bin` |
| **Optimization** | AdamW (`6e-4 -> 6e-5` cosine, 350 warmup, `wd=0.1` on 2D+ tensors only), `B=32 × accum=8` (`262,144 tok/step`, `6,870` steps), `bfloat16` + `torch.compile` |
| **Pretraining Throughput** | `241,399 tok/s` mean (`35.1%` MFU on A100 40GB), `15.64 GB` peak VRAM |
| **SFT Stage** | 2 epochs (`1,026` steps) on `16,414` train / `866` val deduplicated, AST-verified Python chat pairs with prompt loss masking (`-100`) |

---

## Headline Results (Measured on NVIDIA A100-SXM4-40GB, `bfloat16`)

### 1. Pretraining & SFT Held-Out Evaluation (`val_000.bin`, 6.55M tokens + 50-Task Python Sandbox)

| Checkpoint | Tokens / Stage | Val Loss (`T=1024`) | Val PPL (`T=1024`) | Val BPB | AST Valid (%) | pass@1 (%) | pass@5 (%) | pass@1 or 5 (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_88m/step_001145.pt` | 300M pretrain | 2.3434 | 10.42 | 0.8933 | - | - | - | - |
| `base_88m/step_006870.pt` | 1.80B pretrain | **1.8541** | **6.39** | **0.7068** | 84.00% (42/50) | 2.00% (1/50) | 6.00% (3/50) | 6.00% (3/50) |
| `sft_python/best.pt` | +2-ep Python SFT | 1.9486 | 7.02 | 0.7428 | **94.00%** (47/50) | **12.00%** (6/50) | **10.00%** (5/50) | **16.00%** (8/50) |

- SFT lifts greedy `pass@1` **6×** (`2.0% -> 12.0%`), `pass@1 or 5` from `6.0% -> 16.0%`, cuts syntax errors from `8 -> 3`, and shifts `<|end_turn|>` clean stopping from `0/50 -> 47/50` tasks.
- On `sft_python`, response-only SFT validation loss drops from `1.9503` (PPL `7.03`, ep `0.00`) to `0.9438` (PPL `2.57`, ep `2.00`).

![Pretraining Base 88M Curves](benchmarks/reports/pretrain_base_88m.png)
![Base vs SFT Python Benchmark](benchmarks/reports/eval_base_vs_sft.png)

### 2. Controlled 300M-Token Ablations & RoPE Extrapolation (`1,145` steps, matched LR schedule & seed)

| Variant | Params | Val Loss (`T=1024`) | Val PPL (`T=1024`) | Val BPB (`T=1024`) | Val PPL (`T=1536`) | Train Tok/s | Peak Train VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base 88M (RoPE + GQA-4)** | 88,099,584 | 2.3434 | 10.42 | 0.8933 | 11.43 | 241,399 | 15.64 GB |
| **Ablation 1 (Learned Pos + GQA-4)** | 88,886,016 | 2.4293 | 11.35 | 0.9260 | *unsupported* (`ValueError`) | 242,484 | 14.82 GB |
| **Ablation 2 (RoPE + MHA-12)** | 97,536,768 | **2.3366** | **10.35** | **0.8907** | **11.36** | 224,710 | 15.48 GB |

- **RoPE vs. Learned Pos:** At 300M tokens, RoPE outperforms learned absolute embeddings by **-0.93 PPL** (`10.42` vs `11.35`) with `786,432` fewer parameters and natively evaluates out to `T=1536` (`11.43` PPL at 300M, `7.97` PPL at 1.8B), whereas learned positional embeddings hard-fail beyond `T=1024`.
- **GQA-4 vs. MHA-12:** Using 12 KV heads (+9.44M params, -7% train throughput) yields only **-0.07 PPL** (`10.35` vs `10.42`) while costing **3.00× more KV-cache VRAM** at inference.

![3-Way 300M Ablation Comparison](benchmarks/reports/ablation_300m_comparison.png)
![SFT Python Loss Curve](benchmarks/reports/sft_python_loss.png)

### 3. Inference & KV-Cache Profiling (`NVIDIA A100-SXM4-40GB`, `bfloat16`)

| Benchmark | Config | Prompt / Seq | KV Cache | TTFT (ms) | Decode (tok/s) | KV Memory (MB) | Peak VRAM (GB) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **KV-Cache (`B=8`)** | GQA-4 (`base_88m`) | `1024 + 128` | **ON** | 23.04 | **578.2** (**1.50×**) | 108.00 | 0.554 |
| **KV-Cache (`B=8`)** | GQA-4 (`base_88m`) | `1024 + 128` | OFF | 22.37 | 384.8 | 0.00 | 0.687 |
| **GQA-4 vs. MHA-12** | **GQA-4 (`base_88m`)** | `B=32, 512+512=1024` | ON | **42.59** | 2,359.2 | **384.00** (**-66.7%**) | **1.098** |
| **GQA-4 vs. MHA-12** | MHA-12 (`ablation_mha`) | `B=32, 512+512=1024` | ON | 54.16 | 2,549.6 | 1,152.00 | 1.841 |

![Inference KV-Cache and GQA Profile](benchmarks/reports/inference_kv_gqa_profile.png)

---

## Compute Budget Ledger

| Milestone | Scope | Hardware | Account Spend (CU) |
| :--- | :--- | :--- | ---: |
| M1–M2 | Tokenizer + 1.80B Sharding + SFT Data Prep | Local CPU | 0.00 CU |
| M3–M6 | T4 verify, 1.8B Base (`6,870` steps), 2× 300M Ablations, 2-epoch SFT | Colab A100 / T4 | 32.83 CU |
| M7 (GPU) | `eval_python.py` + `profile_kv.py` + `eval_ppl_bpb.py` (`766s` bench) | Colab A100 40GB | 2.59–3.39 CU* |
| M7 (Local) | 5× PNG plots (`plot_metrics.py`), docs, `pytest`, `ruff` | Local CPU | 0.00 CU |
| **Total** | **End-to-End Project** | | **36.22 / 75.00 CU** |

*\*`colab usage` dropped from `139.12 CU` (post-M6) -> `138.32 CU` (pre-M7) -> `135.73 CU` (post-M7 shutdown, `0.00/hr`, 0 active sessions).*

---

## Documentation & Deep Dives

- [docs/architecture.md](docs/architecture.md) — Exact parameter breakdown, RMSNorm/RoPE/GQA/SwiGLU/KV-cache design, inference bottlenecks, and bugs caught in production.
- [docs/ablations.md](docs/ablations.md) — Controlled 300M-token ablation tables, RoPE `T=1536` extrapolation breakdown, and GQA vs. MHA analysis.
- [data/README.md](data/README.md) — `manifest.json` corpus counts, filtering rules, zero-leakage sharding, and SFT dataset curation stats.

---

## Quickstart & Exact Reproduction

### Local CPU Verification (0 Credits)
```bash
pip install -e ".[dev]"
pytest -v
ruff check .
bash scripts/run_smoke_test.sh
```

### Phase 1 — CPU Data Prep (0 Credits)
```bash
python -m nanoforge.tokenizer.train_vocab --output-dir artifacts/tokenizer --vocab-size 16384
python -m nanoforge.data.prepare_shards \
  --tokenizer-dir artifacts/tokenizer \
  --output-dir artifacts/shards \
  --train-tokens 1800000000 \
  --val-tokens 20000000
python -m nanoforge.data.sft_dataset --output-dir artifacts/sft_data
```

### Phase 2 — Pretraining, Ablations & SFT (Colab A100)
```bash
bash scripts/colab_entrypoint.sh pretrain configs/base_88m.yaml
bash scripts/colab_entrypoint.sh ablation configs/ablation_learned_pos.yaml
bash scripts/colab_entrypoint.sh ablation configs/ablation_mha.yaml
bash scripts/colab_entrypoint.sh sft configs/sft_python.yaml
```

### Phase 3 — Quantitative Benchmarks & Plots
```bash
python benchmarks/eval_python.py \
  --base-checkpoint runs/base_88m/step_006870.pt \
  --sft-checkpoint runs/sft_python/best.pt \
  --tokenizer-dir artifacts/tokenizer
python benchmarks/profile_kv.py \
  --base-checkpoint runs/base_88m/step_006870.pt \
  --mha-checkpoint runs/ablation_mha/step_001145.pt
python benchmarks/eval_ppl_bpb.py \
  --checkpoints \
    base_88m_1.8b=runs/base_88m/step_006870.pt \
    sft_python=runs/sft_python/best.pt \
    base_88m_300m=runs/base_88m/step_001145.pt \
    ablation_learned_pos_300m=runs/ablation_learned_pos/step_001145.pt \
    ablation_mha_300m=runs/ablation_mha/step_001145.pt \
  --data-dir artifacts/shards --tokenizer-dir artifacts/tokenizer
python benchmarks/plot_metrics.py \
  --base-metrics artifacts/metrics/base_88m_metrics.jsonl \
  --learned-pos-metrics artifacts/metrics/ablation_learned_pos_metrics.jsonl \
  --mha-metrics artifacts/metrics/ablation_mha_metrics.jsonl \
  --sft-metrics artifacts/metrics/sft_python_metrics.jsonl \
  --profile-kv benchmarks/reports/profile_kv.json \
  --eval-base benchmarks/reports/eval_base.json \
  --eval-sft benchmarks/reports/eval_sft.json
```

---

## Run Locally (Web Playground & Inference Server)

### Option A: Python (`uvicorn`)
```bash
git clone https://github.com/Ronitkapar/nano-forge.git
cd nano-forge

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-serve.txt

# Download the lean inference checkpoint (~169 MB) if not already present
mkdir -p artifacts/weights
curl -L -o artifacts/weights/sft_python_infer.pt \
  https://github.com/Ronitkapar/nano-forge/releases/download/v1.0.0-weights/sft_python_infer.pt

PYTHONPATH=src NANOFORGE_CHECKPOINT=artifacts/weights/sft_python_infer.pt \
  uvicorn nanoforge.serve.app:app --host 0.0.0.0 --port 8080
```

### Option B: Docker
```bash
docker build -t nano-forge .
docker run --rm -p 8080:8080 nano-forge
```

Open `http://localhost:8080` for the landing page, `http://localhost:8080/playground` for the live streaming Python playground, and `http://localhost:8080/health` to verify readiness.

### Deploy to Google Cloud Run (`gcloud`)
`Dockerfile` bakes the lean `sft_python_infer.pt` weights and tokenizer, listens on `${PORT:-8080}`, and `.dockerignore` excludes training logs, shards, and local checkpoints from the build context:

```bash
gcloud run deploy nano-forge \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --port 8080
```
