#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

if [ "$#" -ne 4 ]; then
    echo 'Usage: bash scripts/train_stage2_lwp.sh BASELINE_RUN_DIR NEW_RUN_DIR GPU_COUNT CUDA_VISIBLE_DEVICES' >&2
    exit 2
fi
baseline="$(realpath "$1")"
run="$(realpath -m "$2")"
gpus="$3"
devices="$4"
if [[ ! "$gpus" =~ ^(1|2|4)$ ]]; then
    echo 'Use 1, 2 or 4 GPUs to keep effective batch size 4.' >&2
    exit 2
fi
accumulation=$((4 / gpus))
export CUDA_VISIBLE_DEVICES="$devices" HF_HUB_OFFLINE=1

stage1="$baseline/stage1_les/stage1_model_40000.pth"
baseline_real="$baseline/real_eval_strict"
baseline_les="$baseline/les_validation_lwc_stages"
stage2="$run/stage2_les/stage2_model_30000.pth"
les="$CLOUD4D_ROOT/data/synthetic/large_eddy_simulations"
testset="$CLOUD4D_ROOT/data/Cloud4D_match_results/cloud4d_paired_testset.jsonl"

mkdir -p "$run"
if [ -e "$run/run_manifest.json" ]; then
    echo "Run already exists: $run" >&2
    exit 2
fi
trap 'status=$?; printf "%s\n" "$status" > "$run/exit_code.txt"; printf "STAGE2_LWP_PIPELINE_EXIT_CODE=%s\n" "$status"' EXIT
test -f "$stage1"
test -f "$baseline_les/metrics.json"
test -f "$baseline_real/metrics.json"
test -f "$CLOUD4D_ROOT/data/les.ready"
sha256sum "$stage1" > "$run/stage1.sha256"

python scripts/snapshot_run.py --output "$run" --profile stage2_lwp --gpus "$gpus" --devices "$devices" \
    --gradient-accumulation-steps "$accumulation"
code="$run/source"
mkdir -p "$code"
tar -xzf "$run/source_snapshot.tar.gz" -C "$code"

real_args=(
    --testset "$testset" --real-world "$CLOUD4D_ROOT/data/real_world"
    --stage1-checkpoint "$stage1" --stage2-checkpoint "$stage2"
    --stage2-lwp-conservation --qc strict --occ-threshold-kg-m3 0 --render-first 0
    --output "$run/real_eval_strict"
)
python "$code/src/evaluate_real.py" "${real_args[@]}" --check-data
echo 'STAGE2_LWP_TRAINING_START'
accelerate launch --config_file "$code/deepspeed_config.yaml" --num_processes "$gpus" \
    --num_cpu_threads_per_process 8 "$code/src/train.py" \
    --stage 2 --stage2-lwp-conservation --stage1_checkpoint "$stage1" \
    --data_dir "$les" --volume_dir "$les/volumes" --checkpoint_path "$run/stage2_les" \
    --batch_size 1 --gradient_accumulation_steps "$accumulation" --num-workers 4 \
    --lr 1e-5 --steps 30000 --max_grad_norm 1 --save-every 1000 --validation_frequency 25
test -s "$stage2"
sha256sum -c "$run/stage1.sha256"
echo 'STAGE2_LWP_LES_EVALUATION_START'
python "$code/src/evaluate.py" --data_dir "$les" --volume_dir "$les/volumes" \
    --stage1_checkpoint "$stage1" --stage2_checkpoint "$stage2" \
    --stage2-lwp-conservation --compare-lwc-stages --output "$run/les_validation_lwc_stages"
echo 'STAGE2_LWP_REAL_EVALUATION_START'
python "$code/src/evaluate_real.py" "${real_args[@]}"
python "$code/scripts/compare_stage2_lwc.py" "$baseline" "$run"
echo 'STAGE2_LWP_PIPELINE_COMPLETE'
