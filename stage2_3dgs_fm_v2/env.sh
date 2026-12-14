#!/usr/bin/env bash
source /home/yanshan/cloud4D/scripts/env.sh
export PYTHONPATH="/home/yanshan/cloud4D/stage2_3dgs_fm/dependencies:/home/yanshan/cloud4D${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/home/yanshan/cloud4D/stage2_3dgs_fm_v2/runs/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/home/yanshan/cloud4D/stage2_3dgs_fm_v2/runs/cache/inductor
export WANDB_DIR=/home/yanshan/cloud4D/stage2_3dgs_fm_v2/runs
