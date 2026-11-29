#!/usr/bin/env bash
# v6: continue v5 on training shapes with curved and bar-like parts (rods, dumbbells, hammers, crosses,
# peanuts) as well as the box shapes. Up to v5 the generator only made boxes; the objects the policy
# found hardest (dumbbell, capsule, L-block) are long or round. Held-out testing moves to shapes this
# generator cannot make (ring, cone, octahedron, teardrop). The critic gains 18 shape inputs (zero-init).
#
#   setsid nohup bash scripts/run_v6.sh <seed> > /dev/null 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
SEED=$1
NAME=v6_s$SEED
ST=runs/$NAME/STATUS
BASE=runs/v5_s$SEED/checkpoints/latest.pt
TOTAL=${TOTAL:-3700000000}
SETS="seed=$SEED total_steps=$TOTAL env.object=procedural_curved warp.nconmax=64 warp.njmax=768"
mkdir -p logs runs/$NAME
echo SETUP > $ST
if ! bash scripts/setup_pod.sh > logs/${NAME}_setup.log 2>&1; then echo FAILED_SETUP > $ST; exit 1; fi
echo TRAINING > $ST
if [ -f runs/$NAME/checkpoints/latest.pt ]; then
  /root/venv/bin/python -m training.train_gpu --name $NAME --resume runs/$NAME/checkpoints/latest.pt --set total_steps=$TOTAL >> logs/$NAME.log 2>&1
else
  # shellcheck disable=SC2086
  /root/venv/bin/python -m training.train_gpu --name $NAME --resume $BASE --set $SETS > logs/$NAME.log 2>&1
fi
if grep -q "^done:" logs/$NAME.log; then echo DONE > $ST; else echo FAILED > $ST; fi
