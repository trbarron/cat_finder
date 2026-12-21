#!/bin/bash
#
# Restart cat_finder if it isn't running, or if it's running but wedged.
# Intended to be run periodically (e.g. from cron).
#
# The camera pipeline can hang inside the kernel, leaving the process alive but
# frozen, which a pgrep check alone reports as healthy. A log that has stopped
# growing is the tell.

SCRIPT_NAME="cat_finder"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_FILE="$SCRIPT_DIR/$SCRIPT_NAME.log"
PAUSE_FILE="/tmp/cat_finder.pause"
PAUSE_MAX_SECS=300

# Allow short maintenance/probing runs (auto-expires after 5 min if left behind).
if [ -f "$PAUSE_FILE" ]; then
    PAUSE_AGE=$(( $(date +%s) - $(stat -c %Y "$PAUSE_FILE") ))
    if [ "$PAUSE_AGE" -lt "$PAUSE_MAX_SECS" ]; then
        echo "$SCRIPT_NAME paused for maintenance (${PAUSE_AGE}s/${PAUSE_MAX_SECS}s)"
        exit 0
    fi
    rm -f "$PAUSE_FILE"
fi

# Match only a python interpreter running cat_finder.py (never editors or tail).
PROC_PATTERN="[p]ython.*[ /]$SCRIPT_NAME\.py$"

# Comfortably above the ~41s loop and the camera's startup, so a slow start is
# never mistaken for a hang.
STALE_SECS=600

mapfile -t PIDS < <(pgrep -f "$PROC_PATTERN")

if [ "${#PIDS[@]}" -gt 0 ] && [ -f "$LOG_FILE" ]; then
    AGE=$(( $(date +%s) - $(stat -c %Y "$LOG_FILE") ))

    if [ "$AGE" -gt "$STALE_SECS" ]; then
        echo "$SCRIPT_NAME looks hung - log has not grown in ${AGE}s, restarting"
        # Try graceful SIGTERM first so camera/GPIO can close cleanly; escalate to SIGKILL.
        kill "${PIDS[@]}" 2>/dev/null || true
        for _ in $(seq 1 5); do
            pgrep -f "$PROC_PATTERN" > /dev/null || break
            sleep 1
        done
        mapfile -t PIDS < <(pgrep -f "$PROC_PATTERN")
        if [ "${#PIDS[@]}" -gt 0 ]; then
            kill -9 "${PIDS[@]}" 2>/dev/null || true
            for _ in $(seq 1 5); do
                pgrep -f "$PROC_PATTERN" > /dev/null || break
                sleep 1
            done
        fi
        PIDS=()
    fi
fi

if [ "${#PIDS[@]}" -gt 0 ]; then
    echo "$SCRIPT_NAME is running"
else
    echo "$SCRIPT_NAME is not running, starting it"
    cd "$SCRIPT_DIR" || exit 1
    # -u so the staleness check above sees output promptly; </dev/null so ssh callers don't hang.
    nohup python -u "$SCRIPT_DIR/$SCRIPT_NAME.py" >> "$LOG_FILE" 2>&1 </dev/null &
fi
