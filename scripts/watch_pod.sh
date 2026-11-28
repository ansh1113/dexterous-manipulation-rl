#!/usr/bin/env bash
# Watch one training pod from the local machine until its job reaches a final state, then copy the
# results to this machine and exit. The caller (who holds the Runpod credentials) stops the pod
# when this exits; the exit line says why.
#
#   bash scripts/watch_pod.sh <label> <host> <port> <job> [interval_s]
#     job = v2_s<N>      : watches /workspace/v2/runs/v2_s<N>/STATUS (written by scripts/run_v2.sh)
#     job = ablations    : watches the ablation queue (logs/ablation_queue.DONE + queue process)
#     job = chain        : ablation queue, then the v3 fine-tunes queued behind it (scripts/chain_v3.sh)
#
# Final states (printed as the last line, "WATCH-EXIT <label> <state> ..."):
#   DONE         the job finished normally
#   FAILED       the job reported a failure
#   DIED         status says running but no training process exists (2 checks in a row)
#   UNREACHABLE  SSH failed 3 checks in a row (pod stopped, crashed, or network down)
# Every check is also appended to logs/watch_<label>.log with a timestamp.
set -u
LABEL=$1 HOST=$2 PORT=$3 JOB=$4 INTERVAL=${5:-120}
cd "$(dirname "$0")/.."
mkdir -p logs
LOG=logs/watch_$LABEL.log
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=10 -o StrictHostKeyChecking=accept-new
     -p "$PORT" -i "$HOME/.ssh/id_ed25519" "root@$HOST")
RSYNC_E="ssh -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -p $PORT -i $HOME/.ssh/id_ed25519"

if [ "$JOB" = ablations ]; then
  # bracketed patterns never match the pgrep command line itself
  REMOTE='cd /workspace/dexterous-manipulation-rl 2>/dev/null || exit 3
    if [ -f logs/ablation_queue.DONE ]; then s=DONE; else s=TRAINING; fi
    pgrep -f "[r]un_ablations" >/dev/null && p=ALIVE || p=NOPROC
    last=$(ls -t logs/abl_*.log 2>/dev/null | head -1)
    echo "$s $p $(basename "${last:-none}") $(grep "^\[" "${last:-/dev/null}" 2>/dev/null | tail -1 | cut -c1-60)"'
elif [ "$JOB" = chain ]; then
  REMOTE='cd /workspace/v2 2>/dev/null || exit 3
    if [ -f logs/v3_queue.DONE ]; then s=DONE; else s=TRAINING; fi
    pgrep -f "[c]hain_v3" >/dev/null && p=ALIVE || p=NOPROC
    echo "$s $p $(tail -1 logs/v3_queue.log 2>/dev/null | cut -c1-70)"'
else
  REMOTE="cd /workspace/v2 2>/dev/null || exit 3
    s=\$(cat runs/$JOB/STATUS 2>/dev/null || echo NONE)
    pgrep -f '[t]raining.train_gpu' >/dev/null && p=ALIVE || p=NOPROC
    echo \"\$s \$p \$(grep '^\[' logs/$JOB.log 2>/dev/null | tail -1 | cut -c1-60)\""
fi

sync_results() {
  mkdir -p runs logs
  if [ "$JOB" = ablations ] || [ "$JOB" = chain ]; then
    rsync -rlz --no-owner --no-group -e "$RSYNC_E" --include='abl_*/***' --exclude='*' \
      "root@$HOST:/workspace/dexterous-manipulation-rl/runs/" runs/ 2>&1 | tail -2
    rsync -rlz --no-owner --no-group -e "$RSYNC_E" "root@$HOST:/workspace/dexterous-manipulation-rl/logs/" logs/ 2>&1 | tail -2
    if [ "$JOB" = chain ]; then
      rsync -rlz --no-owner --no-group -e "$RSYNC_E" --include='v3_s*/***' --exclude='*' "root@$HOST:/workspace/v2/runs/" runs/ 2>&1 | tail -2
      rsync -rlz --no-owner --no-group -e "$RSYNC_E" --include='v3*' --exclude='*' "root@$HOST:/workspace/v2/logs/" logs/ 2>&1 | tail -2
    fi
  else
    rsync -rlz --no-owner --no-group -e "$RSYNC_E" "root@$HOST:/workspace/v2/runs/$JOB/" "runs/$JOB/" 2>&1 | tail -2
    rsync -rlz --no-owner --no-group -e "$RSYNC_E" --include="$JOB*" --exclude='*' \
      "root@$HOST:/workspace/v2/logs/" logs/ 2>&1 | tail -2
  fi
}

misses=0 noproc=0 state=""
while true; do
  out=$("${SSH[@]}" "$REMOTE" 2>/dev/null)
  rc=$?
  echo "$(date '+%F %T') rc=$rc $out" >> "$LOG"
  if [ $rc -ne 0 ] || [ -z "$out" ]; then
    misses=$((misses + 1))
    [ $misses -ge 3 ] && { state=UNREACHABLE; break; }
  else
    misses=0
    s=${out%% *}; rest=${out#* }; p=${rest%% *}
    case "$s" in
      DONE) state=DONE; break ;;
      FAILED*) state=FAILED; break ;;
      TRAINING)
        if [ "$p" = NOPROC ]; then noproc=$((noproc + 1)); [ $noproc -ge 2 ] && { state=DIED; break; }
        else noproc=0; fi ;;
    esac
  fi
  sleep "$INTERVAL"
done

[ "$state" != UNREACHABLE ] && sync_results
echo "$(date '+%F %T') final $state" >> "$LOG"
echo "WATCH-EXIT $LABEL $state at $(date '+%F %T') | last: $(tail -2 "$LOG" | head -1)"
