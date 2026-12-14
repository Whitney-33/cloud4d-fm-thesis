#!/bin/bash
# PROTOCOL 6.z.5: one FM-R ablation arm: pilot -> screen -> long -> lock / smoke / single real eval / compare.
# usage: run_ablation.sh <config name> <tag>
V2=$HOME/cloud4D/stage2_3dgs_fm_v2
source $V2/env.sh >/dev/null
cd $HOME/cloud4D
LOG=$V2/runs/workflow.log
note() { echo "[$(date -u +%FT%TZ)] $*" >> $LOG; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
n=$1; tag=$2
for phase in pilot screen long; do
  note "$n $phase start (PROTOCOL 6.z.5 $tag)"
  python -u -m stage2_3dgs_fm_v2.scripts.train $n $phase > $V2/runs/arms/${phase}_$n.log 2>&1
  rc=$?; note "$n $phase exit $rc"
  [ $rc -eq 0 ] || exit $rc
done
bash $V2/scripts/final_one.sh $n
note "final $n chain exit $?"
