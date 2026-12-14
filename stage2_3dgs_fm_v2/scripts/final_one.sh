#!/bin/bash
# Re-run PROTOCOL 6.z for one arm whose training already ended (same steps as final_chain.sh), then the comparison.
V2=$HOME/cloud4D/stage2_3dgs_fm_v2
source $V2/env.sh >/dev/null
cd $HOME/cloud4D
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$V2/runs/workflow.log
note() { echo "[$(date -u +%FT%TZ)] $*" >> $LOG; }
n=$1; d=$V2/runs/final/$n
if pgrep -f "scripts.train $n long" >/dev/null; then echo "still training"; exit 1; fi
mkdir -p $d
note "final $n: locking on LES (rerun)"
python -u -m stage2_3dgs_fm_v2.scripts.lock_final $n > $d/lock.log 2>&1 || { note "final $n: LOCK FAILED"; exit 1; }
note "final $n: locked $(grep LOCKED $d/lock.log)"
rm -rf $d/smoke
python -u -m stage2_3dgs_fm_v2.scripts.real_eval $n --camera-only 20230705_100215 --output $d/smoke > $d/smoke.log 2>&1 || { note "final $n: SMOKE TEST FAILED"; exit 1; }
note "final $n: smoke test ok"
if [ -f $d/real_eval_strict/metrics.json ]; then note "final $n: real evaluation already exists, not re-run"; else
  python -u -m stage2_3dgs_fm_v2.scripts.real_eval $n > $d/real_eval.log 2>&1 || { note "final $n: REAL EVAL FAILED"; exit 1; }
  note "final $n: real evaluation done $(grep '^REAL' $d/real_eval.log)"; fi
python -u -m stage2_3dgs_fm_v2.scripts.real_compare > $V2/runs/final/compare.log 2>&1
note "final compare exit $? -> runs/final/comparison.md"
