#!/usr/bin/env bash
# Train every ablation variant x seed on the GPU, one after another, with an identical budget.
# Seed-major order: all variants for seed 0 first, so every completed seed is a full comparison.
# Safe to re-run: finished runs (runs/<name>/DONE) are skipped, interrupted runs resume from latest.pt.
#
#   setsid nohup bash scripts/run_ablations.sh > logs/ablation_queue.log 2>&1 &
#
# Writes logs/ablation_queue.DONE when every run has finished.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/root/venv/bin/python}
STEPS=${STEPS:-250000000}
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p logs
rm -f logs/ablation_queue.DONE

declare -A OVERRIDES=(
  [full]=""
  [no_dr]="env.dr.enabled=false"
  [no_curriculum]="curriculum.enabled=false"
  [symmetric]="model.asymmetric=false"
  [no_smooth]="env.reward.smooth_weight=0.0"
  [latency_dr]="env.action_delay_max=2"
)
# latency_dr is an extension, not an ablation: full system + random 0-100 ms action delay during training,
# added after stress tests showed the full policy collapses with a single 50 ms step of delay.
VARIANTS=${VARIANTS:-"full no_dr no_curriculum symmetric no_smooth latency_dr"}

for seed in $SEEDS; do
  for v in $VARIANTS; do
    name="abl_${v}_s${seed}"
    if [ -f "runs/$name/DONE" ]; then echo "skip $name (done)"; continue; fi
    echo "=== $(date) start $name"
    if [ -f "runs/$name/checkpoints/latest.pt" ]; then
      $PY -m training.train_gpu --name "$name" --resume "runs/$name/checkpoints/latest.pt" >> "logs/$name.log" 2>&1
    else
      # shellcheck disable=SC2086
      $PY -m training.train_gpu --name "$name" --set total_steps=$STEPS seed=$seed ${OVERRIDES[$v]} \
        > "logs/$name.log" 2>&1
    fi
    if grep -q "^done:" "logs/$name.log"; then
      touch "runs/$name/DONE"; echo "=== $(date) finished $name"
    else
      echo "=== $(date) FAILED $name"; tail -n 20 "logs/$name.log"
    fi
  done
done
touch logs/ablation_queue.DONE
echo "=== $(date) queue finished"
