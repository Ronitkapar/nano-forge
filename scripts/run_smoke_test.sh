#!/usr/bin/env bash
# End-to-end offline CPU/T4 verification (~20s, 0 Colab credits).
set -euo pipefail

export PYTHONPATH="src:${PYTHONPATH:-}"

echo "[1/5] Running pytest unit test suite..."
pytest -v

echo "[2/5] Training tiny smoke-test BPE tokenizer & synthetic shards..."
python - <<'PY'
from nanoforge.tokenizer.bpe import ByteLevelBPE
from nanoforge.data.prepare_shards import prepare_shards
from nanoforge.data.sft_dataset import prepare_sft_jsonl

corpus = [
    "def fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    return [a, b]\n" * 20,
    "Rotary Position Embeddings rotate queries and keys in 2D subspaces.\n" * 20,
]
tok = ByteLevelBPE().train(corpus, vocab_size=512)
tok.save("artifacts/debug_tokenizer")
prepare_shards(
    tokenizer_dir="artifacts/debug_tokenizer",
    output_dir="artifacts/debug_shards",
    train_tokens=50_000,
    val_tokens=10_000,
    shard_size=50_000,
    synthetic=True,
)
prepare_sft_jsonl("artifacts/debug_sft", synthetic=True)
PY

echo "[3/5] Running 30-step tiny pretraining smoke test..."
python -m nanoforge.train.pretrain --config configs/debug_tiny.yaml

echo "[4/5] Running 1-epoch tiny SFT smoke test..."
python -m nanoforge.train.sft \
    --config configs/sft_python.yaml \
    --base-checkpoint runs/debug_tiny/latest.pt \
    --tokenizer-dir artifacts/debug_tokenizer \
    --sft-data-dir artifacts/debug_sft \
    --output-dir runs/debug_sft \
    --dtype float32 \
    --epochs 1 \
    --max-seq-len 256

echo "[5/5] Testing autoregressive generation with KV cache..."
python -m nanoforge.model.generate \
    --checkpoint runs/debug_sft/best_sft.pt \
    --tokenizer-dir artifacts/debug_tokenizer \
    --prompt "Write a Python function to reverse a string." \
    --chat \
    --max-new-tokens 24 \
    --greedy

echo "ALL SMOKE TESTS PASSED!"
