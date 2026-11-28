#!/usr/bin/env bash
# v3: fine-tune the 1B-step v1 policy (runs/gpu_full) with per-episode actuation delay of 0-100 ms.
#
# Why: on the standard benchmark v1 is the strongest policy at zero delay (100% cube, best on the
# held-out shapes) but fails completely at 100 ms. Training v1's recipe with random delay from
# scratch (ablation latency_dr) fixed the delay but, at 250M steps, lost shape generalization. v2
# (procedural shapes, wider ranges, 10-500 g) spent its capacity on conditions harder than any test
# object (friction < 0.5: 34% success) and plateaued. Fine-tuning v1 keeps its skill and adds the
# robustness.
#
#   setsid nohup bash scripts/run_v3.sh <seed> > /dev/null 2>&1 < /dev/null &
#
# Same STATUS protocol as run_v2.sh: runs/v3_s<seed>/STATUS = SETUP -> TRAINING -> DONE | FAILED*.
set -uo pipefail
cd "$(dirname "$0")/.."
SEED=$1
NAME=v3_s$SEED
ST=runs/$NAME/STATUS
BASE=runs/gpu_full/checkpoints/latest.pt
SETS="seed=$SEED env.action_delay_max=2 total_steps=1600000000"
mkdir -p logs runs/$NAME
echo SETUP > $ST
if ! bash scripts/setup_pod.sh > logs/${NAME}_setup.log 2>&1; then echo FAILED_SETUP > $ST; exit 1; fi
echo TRAINING > $ST
if [ -f runs/$NAME/checkpoints/latest.pt ]; then   # resume our own run
  /root/venv/bin/python -m training.train_gpu --name $NAME --resume runs/$NAME/checkpoints/latest.pt >> logs/$NAME.log 2>&1
else                                                # start from v1
  # shellcheck disable=SC2086
  /root/venv/bin/python -m training.train_gpu --name $NAME --resume $BASE --set $SETS > logs/$NAME.log 2>&1
fi
if grep -q "^done:" logs/$NAME.log; then echo DONE > $ST; else echo FAILED > $ST; fi
