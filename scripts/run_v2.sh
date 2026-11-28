#!/usr/bin/env bash
# Train one seed of the v2 policy on a fresh pod (code + results on the shared network volume).
#
#   setsid nohup bash scripts/run_v2.sh <seed> > /dev/null 2>&1 < /dev/null &
#   EXTRA="total_steps=1500000000" bash scripts/run_v2.sh 0      # optional overrides (also on resume)
#
# Progress is recorded in runs/v2_s<seed>/STATUS, the single source of truth for watchers:
#   SETUP -> TRAINING -> DONE      (or FAILED_SETUP / FAILED, with the log tail in logs/)
# Re-running resumes from runs/v2_s<seed>/checkpoints/latest.pt if it exists.
set -uo pipefail
cd "$(dirname "$0")/.."
SEED=$1
NAME=v2_s$SEED
ST=runs/$NAME/STATUS
mkdir -p logs runs/$NAME
echo SETUP > $ST
if ! bash scripts/setup_pod.sh > logs/${NAME}_setup.log 2>&1; then echo FAILED_SETUP > $ST; exit 1; fi
SETS=""
[ -n "${EXTRA:-}" ] && SETS="--set ${EXTRA}"
echo TRAINING > $ST
if [ -f runs/$NAME/checkpoints/latest.pt ]; then
  # shellcheck disable=SC2086
  /root/venv/bin/python -m training.train_gpu --name $NAME --resume runs/$NAME/checkpoints/latest.pt $SETS >> logs/$NAME.log 2>&1
else
  # shellcheck disable=SC2086
  /root/venv/bin/python -m training.train_gpu --config configs/gpu_v2.yaml --name $NAME --set seed=$SEED ${EXTRA:-} \
    > logs/$NAME.log 2>&1
fi
if grep -q "^done:" logs/$NAME.log; then echo DONE > $ST; else echo FAILED > $ST; fi
