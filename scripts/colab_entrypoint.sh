#!/usr/bin/env bash
# Unified entrypoint for colab-cli / Colab Pro A100 runs.
# Usage:
#   bash scripts/colab_entrypoint.sh prep_cpu
#   bash scripts/colab_entrypoint.sh pretrain configs/base_88m.yaml
#   bash scripts/colab_entrypoint.sh ablation configs/ablation_learned_pos.yaml
#   bash scripts/colab_entrypoint.sh ablation configs/ablation_mha.yaml
#   bash scripts/colab_entrypoint.sh sft configs/sft_python.yaml
#   bash scripts/colab_entrypoint.sh profile

set -euo pipefail

MODE="${1:-pretrain}"
CONFIG="${2:-configs/base_88m.yaml}"
DRIVE_ROOT="${NANOFORGE_DRIVE_ROOT:-/content/drive/MyDrive/nano-forge}"
LOCAL_SHARDS="${NANOFORGE_LOCAL_SHARDS:-/content/shards}"
AUTO_UNASSIGN="${NANOFORGE_AUTO_UNASSIGN:-1}"

echo "[colab-entrypoint] Mode=${MODE} | Config=${CONFIG} | Drive=${DRIVE_ROOT}"

pip install -q --no-deps -e .
pip install -q pyyaml regex datasets tokenizers matplotlib tqdm

stage_shards() {
    if [ -d "${DRIVE_ROOT}/shards" ]; then
        mkdir -p "${LOCAL_SHARDS}"
        echo "[colab-entrypoint] Staging shards ${DRIVE_ROOT}/shards -> ${LOCAL_SHARDS}..."
        rsync -ah --info=progress2 "${DRIVE_ROOT}/shards/" "${LOCAL_SHARDS}/"
    else
        echo "[colab-entrypoint] WARNING: ${DRIVE_ROOT}/shards not found. Ensure shards exist."
    fi
    if [ -d "${DRIVE_ROOT}/tokenizer" ] && [ ! -d "artifacts/tokenizer" ]; then
        mkdir -p artifacts/tokenizer
        cp -r "${DRIVE_ROOT}/tokenizer/"* artifacts/tokenizer/
    fi
}

UNASSIGN_FLAG=""
if [ "${AUTO_UNASSIGN}" = "1" ]; then
    UNASSIGN_FLAG="--auto-unassign"
fi

case "${MODE}" in
    prep_cpu)
        echo "[colab-entrypoint] CPU Prep: Training 16,384 BPE vocab + 1.8B uint16 shards + SFT JSONL"
        python -m nanoforge.tokenizer.train_vocab --output-dir "${DRIVE_ROOT}/tokenizer" --vocab-size 16384
        python -m nanoforge.data.prepare_shards \
            --tokenizer-dir "${DRIVE_ROOT}/tokenizer" \
            --output-dir "${DRIVE_ROOT}/shards" \
            --train-tokens 1800000000 \
            --val-tokens 20000000
        python -m nanoforge.data.sft_dataset --output-dir "${DRIVE_ROOT}/sft_data"
        ;;
    pretrain|ablation)
        stage_shards
        python -m nanoforge.train.pretrain \
            --config "${CONFIG}" \
            --data-dir "${LOCAL_SHARDS}" \
            --tokenizer-dir artifacts/tokenizer \
            ${UNASSIGN_FLAG}
        ;;
    sft)
        if [ -d "${DRIVE_ROOT}/tokenizer" ] && [ ! -d "artifacts/tokenizer" ]; then
            mkdir -p artifacts/tokenizer
            cp -r "${DRIVE_ROOT}/tokenizer/"* artifacts/tokenizer/
        fi
        python -m nanoforge.train.sft \
            --config "${CONFIG}" \
            --tokenizer-dir artifacts/tokenizer \
            --sft-data-dir "${DRIVE_ROOT}/sft_data" \
            ${UNASSIGN_FLAG}
        ;;
    profile)
        python benchmarks/profile_kv.py --output-dir "${DRIVE_ROOT}/reports"
        ;;
    *)
        echo "Unknown mode: ${MODE}. Choose: prep_cpu | pretrain | ablation | sft | profile"
        exit 1
        ;;
esac
