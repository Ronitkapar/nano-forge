# nano-forge

A clean, modular, reproducible PyTorch implementation of an **88.1M-parameter decoder-only Transformer** and **16,384-vocab Byte-Level BPE tokenizer** built from first principles for Python code & technical documentation—designed to train end-to-end (pretraining, 2 controlled ablations, SFT, and benchmarks) inside a strict **75 Colab Pro A100 compute-unit budget (~6.2–7.8 GPU hours)**.

## Architecture & Baseline Spec

| Component | Spec |
| :--- | :--- |
| Model | `nano-forge-88m` (`88,099,584` total / `75,516,672` non-embedding params) |
| Backbone | `L=12`, `d_model=768`, `n_heads=12`, `n_kv_heads=4` (GQA 3:1), `d_ff=2048` (SwiGLU), RMSNorm, RoPE, weight tying |
| Tokenizer | Byte-level BPE (`V=16,384`, 8 reserved special tokens, Python indentation-preserving regex, lossless round-trip) |
| Pretraining Corpus | 1.80B tokens (`70% codeparrot/codeparrot-clean` + `30% HuggingFaceFW/fineweb-edu`) + 20M strict holdout val |
| SFT Corpus | `iamtarun/python_code_instructions_18k_alpaca` + `codeparrot/self-instruct-starcoder` (deduplicated + AST-verified) |
| Optimization | AdamW (`6e-4 -> 6e-5` cosine, 350 warmup, `wd=0.1` on 2D+ only), `B=32 × accum=8` (262,144 tok/step), `bf16` + `torch.compile` |

## Quickstart (Local CPU / T4 Verification — 0 Credits)

```bash
pip install -e ".[dev]"
bash scripts/run_smoke_test.sh
```

## End-to-End Execution Workflow (`agy cli` + `colab-cli`)

### Phase 1 — CPU Prep (0 A100 Credits)
```bash
python -m nanoforge.tokenizer.train_vocab --output-dir artifacts/tokenizer --vocab-size 16384
python -m nanoforge.data.prepare_shards \
  --tokenizer-dir artifacts/tokenizer \
  --output-dir artifacts/shards \
  --train-tokens 1800000000 \
  --val-tokens 20000000
python -m nanoforge.data.sft_dataset --output-dir artifacts/sft_data
```

### Phase 2 — Colab Pro A100 Runs (Auto-Resume + Auto-Unassign)
Copy `artifacts/{tokenizer,shards,sft_data}` to Google Drive (`MyDrive/nano-forge/`), then run via `colab-cli` or `scripts/colab_runner.ipynb`:
```bash
bash scripts/colab_entrypoint.sh pretrain configs/base_88m.yaml
NANOFORGE_AUTO_UNASSIGN=0 bash scripts/colab_entrypoint.sh ablation configs/ablation_learned_pos.yaml
bash scripts/colab_entrypoint.sh ablation configs/ablation_mha.yaml
bash scripts/colab_entrypoint.sh sft configs/sft_python.yaml
```

### Phase 3 — Evaluation, Profiling & Ablation Charts
```bash
python benchmarks/eval_python.py \
  --base-checkpoint runs/base_88m/step_006870.pt \
  --sft-checkpoint runs/sft_python/best_sft.pt
python benchmarks/profile_kv.py
python benchmarks/plot_metrics.py \
  --runs base=runs/base_88m/metrics.jsonl learned_pos=runs/ablation_learned_pos/metrics.jsonl mha=runs/ablation_mha/metrics.jsonl
```
