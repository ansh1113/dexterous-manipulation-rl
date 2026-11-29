#!/usr/bin/env bash
# v5: continue the final v4 policy with wider mass and motor-strength ranges.
# v4 trained on 20-200 g objects and 0.85-1.15x motor strength; pushed beyond them it fell to
# 76.5% at 500 g and 51.5% at half strength. This stage widens both ranges (mass log-uniform,
# so light and heavy objects stay equally common) and keeps everything else as in v4.
#
#   setsid nohup bash scripts/run_v5.sh <seed> > /dev/null 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
SEED=$1
NAME=v5_s$SEED
ST=runs/$NAME/STATUS
BASE=runs/v4_s$SEED/checkpoints/latest.pt
TOTAL=${TOTAL:-3100000000}
SETS="seed=$SEED total_steps=$TOTAL env.dr.object_mass=[0.02,0.5] env.dr.object_mass_log=true env.dr.actuator_kp_scale=[0.5,1.3] env.dr.force_limit_scale=[0.5,1.3]"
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
