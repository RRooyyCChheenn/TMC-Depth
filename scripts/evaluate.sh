#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GPU="${GPU:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-2}"

cd "${PROJECT_ROOT}"
PYTHONPATH=.:.. python -u src/evaluate.py \
  --ckpt checkpoints/mm26_depth_vits.pth \
  --config configs/train_release.yaml \
  --save_dir outputs/evaluation \
  --gpu "${GPU}" \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --align_method ls_shift \
  --stage_epoch 79 \
  --use_trainer_val_split \
  --seed 42
