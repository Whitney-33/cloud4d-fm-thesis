#!/usr/bin/env bash
# Source from any directory; never needs sudo or root.
CLOUD4D_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CLOUD4D_ROOT
source "$CLOUD4D_ROOT/.venv/bin/activate"
export TORCH_HOME="$CLOUD4D_ROOT/.cache/torch"
export HF_HOME="$CLOUD4D_ROOT/.cache/huggingface"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$CLOUD4D_ROOT/logs"
export OPENCV_IO_ENABLE_OPENEXR=1
cd "$CLOUD4D_ROOT"
