#!/usr/bin/env bash
# Re-run run_vast.py until iter_run.sh emits __ITER_RUN_DONE__ in the latest
# log or our local launcher returns clean. Without this, every SSH disconnect
# (Vast proxy seems to reset our channel every 2-3 minutes) requires a manual
# re-attach.
#
# Same env vars as run_vast.py: VAST_OFFER_TYPE, VAST_VARIANTS,
# VAST_OFFER_BLACKLIST, VAST_AUTO_DESTROY, etc.
#
# Usage: ./run_vast_loop.sh <git-ref> [max-attempts]

set -u

GIT_REF="${1:?usage: run_vast_loop.sh <git-ref> [max-attempts]}"
MAX_ATTEMPTS="${2:-40}"
SLEEP_BETWEEN=5

mkdir -p vast_logs

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "================ run_vast_loop attempt $attempt/$MAX_ATTEMPTS ================"
  out="vast_logs/loop_attempt_${attempt}.out"
  python3 -u run_vast.py --git-ref "$GIT_REF" 2>&1 | tee "$out"

  # Find the latest vast_run_*.log written during this attempt.
  latest_log=$(ls -t vast_logs/vast_run_*.log 2>/dev/null | head -1)
  if [ -n "$latest_log" ] && grep -q "__ITER_RUN_DONE__" "$latest_log" 2>/dev/null; then
    echo "[loop] saw __ITER_RUN_DONE__ in $latest_log -- training complete."
    exit 0
  fi
  # Also stop if launcher exited cleanly with "Remote training completed" or
  # auto-destroy fired (training_returned=True path).
  if grep -q "Remote training log captured" "$out" && grep -q "auto-destroying\|Destroying Vast instance" "$out"; then
    echo "[loop] launcher exited cleanly with auto-destroy -- done."
    exit 0
  fi
  echo "[loop] launcher exited (disconnect?); re-attaching in ${SLEEP_BETWEEN}s..."
  sleep "$SLEEP_BETWEEN"
done

echo "[loop] exhausted $MAX_ATTEMPTS attempts."
exit 1
