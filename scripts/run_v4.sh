#!/usr/bin/env bash
# v4: continue v3 (v1 + random 0-100 ms delay) on procedurally generated training shapes, with v1's
# physics ranges. v3 matches v1 with no delay and is robust to delay on the cube, but under 100 ms
# its held-out shapes collapse (L-block 13%, capsule 18%) because v1/v3 only ever trained on a cube;
# v2 (procedural shapes) keeps them at 36% / 41%. The critic's input grows by the 18 shape
# parameters; the new weights start at zero (training/train_gpu.py: expand_privileged).
#
#   setsid nohup bash scripts/run_v4.sh <seed> > /dev/null 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
SEED=$1
NAME=v4_s$SEED
ST=runs/$NAME/STATUS
BASE=runs/v3_s$SEED/checkpoints/latest.pt
TOTAL=${TOTAL:-2000000000}   # override to continue a finished run, e.g. TOTAL=2800000000
SETS="seed=$SEED total_steps=$TOTAL env.object=procedural env.dr.procedural_shapes=true env.dr.object_size_scale=[0.85,1.15] warp.nconmax=48 warp.njmax=640"
mkdir -p logs runs/$NAME
echo SETUP > $ST
if ! bash scripts/setup_pod.sh > logs/${NAME}_setup.log 2>&1; then echo FAILED_SETUP > $ST; exit 1; fi
echo TRAINING > $ST
if [ -f runs/$NAME/checkpoints/latest.pt ]; then   # resume our own run
  /root/venv/bin/python -m training.train_gpu --name $NAME --resume runs/$NAME/checkpoints/latest.pt --set total_steps=$TOTAL >> logs/$NAME.log 2>&1
else                                                # start from v3 (same seed)
  # shellcheck disable=SC2086
  /root/venv/bin/python -m training.train_gpu --name $NAME --resume $BASE --set $SETS > logs/$NAME.log 2>&1
fi
if grep -q "^done:" logs/$NAME.log; then echo DONE > $ST; else echo FAILED > $ST; fi
