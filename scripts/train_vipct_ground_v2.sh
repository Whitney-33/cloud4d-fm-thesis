#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
VIPCT_V2_RUN="$CLOUD4D_ROOT/runs/vipct_ground_v2_$(date -u +%Y%m%dT%H%M%SZ)"
VIPCT_V2_STATS="$CLOUD4D_ROOT/runs/vipct_ground_v2_calibration/image_statistics.json"
test -f "$VIPCT_V2_STATS"
mkdir -p "$VIPCT_V2_RUN" "$CLOUD4D_ROOT/logs"
printf '%s\n' "$VIPCT_V2_RUN" > "$CLOUD4D_ROOT/logs/latest_vipct_v2_run.txt"
printf '%s\n' "$VIPCT_V2_RUN" > "$CLOUD4D_ROOT/logs/latest_vipct_run.txt"
printf '%s\n' "$$" > "$VIPCT_V2_RUN/launcher.pid"
exec > "$VIPCT_V2_RUN/train.log" 2>&1
trap 'vipct_v2_exit=$?; printf "%s\n" "$vipct_v2_exit" > "$VIPCT_V2_RUN/exit_code.txt"; echo "VIPCT_EXIT_CODE=$vipct_v2_exit"' EXIT
echo "RUN_ROOT=$VIPCT_V2_RUN"
python scripts/vipct_baseline.py check > "$VIPCT_V2_RUN/projection_check.json"
python scripts/vipct_baseline.py train --output "$VIPCT_V2_RUN" \
    --recipe ground_v2 --loss mse --max-grad-norm 1 \
    --image-statistics "$VIPCT_V2_STATS" --min-steps 10000 --patience 12 \
    --calibrate-noise-floor --evaluate "$@"
