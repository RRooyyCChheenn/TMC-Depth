#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29512}"
CONFIG="${CONFIG:-configs/train_release.yaml}"
TORCHRUN="${TORCHRUN:-torchrun}"

cd "${PROJECT_ROOT}"
PYTHONPATH=.:.. "${TORCHRUN}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  src/train.py \
  --config "${CONFIG}"
