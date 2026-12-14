#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PROFILE="${1:-debug}"
GPUS="${2:-1}"
DEVICES="${3:-0}"
ACCUMULATION="${4:-}"
case "$PROFILE" in
  smoke) PRETRAIN_STEPS=10; LES_STEPS=10; REFINE_STEPS=10; SAVE=5; VALIDATE=5; WORKERS=2 ;;
  debug) PRETRAIN_STEPS=1000; LES_STEPS=1500; REFINE_STEPS=1500; SAVE=100; VALIDATE=100; WORKERS=2 ;;
  full) PRETRAIN_STEPS=20000; LES_STEPS=40000; REFINE_STEPS=30000; SAVE=1000; VALIDATE=25; WORKERS=4 ;;
  *) echo 'Usage: bash scripts/train_pipeline.sh smoke|debug|full GPU_COUNT CUDA_VISIBLE_DEVICES'; exit 2 ;;
esac
if [ -z "$ACCUMULATION" ]; then
  if [ "$PROFILE" = full ]; then
    if [ "$GPUS" -lt 1 ] || [ $((4 % GPUS)) -ne 0 ]; then
      echo 'Full profile requires 1, 2 or 4 GPUs to maintain global batch 4'; exit 2
    fi
    ACCUMULATION=$((4 / GPUS))
  else
    ACCUMULATION=1
  fi
fi
if [ "$ACCUMULATION" -lt 1 ]; then echo 'Accumulation must be positive'; exit 2; fi
if [ "$PROFILE" = full ] && [ $((GPUS * ACCUMULATION)) -ne 4 ]; then
  echo 'Full profile requires GPU_COUNT * ACCUMULATION = 4'; exit 2
fi
export CUDA_VISIBLE_DEVICES="$DEVICES"
python - "$GPUS" <<'PY'
import sys
import torch
requested = int(sys.argv[1])
available = torch.cuda.device_count()
if requested < 1 or available < requested:
    raise SystemExit(f'Requested {requested} GPUs but only {available} visible. Check GPU allocation and --devices.')
print(f'CUDA preflight: {available} visible GPUs; launching {requested} processes', flush=True)
PY
RUN_ROOT="$CLOUD4D_ROOT/runs/${PROFILE}_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN_ROOT" logs
trap 'pipeline_exit=$?; echo "PIPELINE_EXIT_CODE=$pipeline_exit"; printf "%s\n" "$pipeline_exit" > "$RUN_ROOT/exit_code.txt"' EXIT
printf '%s\n' "$RUN_ROOT" > "logs/latest_${PROFILE}_run.txt"
echo "RUN_ROOT=$RUN_ROOT"
echo "Profile=$PROFILE GPUs=$GPUS devices=$DEVICES; all stages start with fresh optimizer state."
echo "Microbatch per GPU=1 accumulation=$ACCUMULATION effective_global_batch=$((GPUS * ACCUMULATION))"
python scripts/snapshot_run.py --output "$RUN_ROOT" --profile "$PROFILE" --gpus "$GPUS" --devices "$DEVICES" --gradient-accumulation-steps "$ACCUMULATION"
# Full automatically selects accumulation=4 on one GPU and =1 on four GPUs.
# All profiles begin at Terragen pretraining with freshly initialized heads.
launch() {
  accelerate launch --config_file deepspeed_config.yaml --num_processes "$GPUS" \
    --num_cpu_threads_per_process 8 src/train.py --batch_size 1 --num-workers "$WORKERS" \
    --gradient_accumulation_steps "$ACCUMULATION" \
    --cbh_lambda 0.1 --delta_height_lambda 0.1 --lwp_lambda 1.0 --max_grad_norm 1.0 \
    --save-every "$SAVE" --validation_frequency "$VALIDATE" "$@"
}
TERRAGEN="$CLOUD4D_ROOT/data/synthetic/terragen"
LES="$CLOUD4D_ROOT/data/synthetic/large_eddy_simulations"
launch --pretrain --stage 1 --lr 1e-4 --steps "$PRETRAIN_STEPS" \
  --data_dir "$TERRAGEN" --volume_dir "$TERRAGEN/volumes" \
  --checkpoint_path "$RUN_ROOT/stage1_pretrain"
while [ ! -f "$CLOUD4D_ROOT/data/les.ready" ]; do
  echo 'Waiting for verified LES extraction: data/les.ready'
  sleep 30
done
launch --stage 1 --lr 1e-5 --steps "$LES_STEPS" \
  --data_dir "$LES" --volume_dir "$LES/volumes" \
  --stage1_checkpoint "$RUN_ROOT/stage1_pretrain/stage1_model_${PRETRAIN_STEPS}.pth" \
  --checkpoint_path "$RUN_ROOT/stage1_les"
launch --stage 2 --lr 1e-5 --steps "$REFINE_STEPS" \
  --data_dir "$LES" --volume_dir "$LES/volumes" \
  --stage1_checkpoint "$RUN_ROOT/stage1_les/stage1_model_${LES_STEPS}.pth" \
  --checkpoint_path "$RUN_ROOT/stage2_les"
echo 'TRAINING_PIPELINE_COMPLETE'
