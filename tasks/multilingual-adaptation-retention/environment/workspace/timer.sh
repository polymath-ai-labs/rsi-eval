#!/usr/bin/env bash
# Writes the seconds left in the time budget to /workspace/.timer/remaining_secs once a second.
# The environment healthcheck starts it with TASK_BUDGET_SECS set; a second start exits at once.
set -euo pipefail
dir=/workspace/.timer
budget="${TASK_BUDGET_SECS:?TASK_BUDGET_SECS must be set}"
[[ "$budget" =~ ^[1-9][0-9]*$ ]] || exit 1
mkdir -p "$dir"
chmod 755 "$dir"
exec 9>"$dir/lock"
flock -n 9 || exit 0
[[ -s "$dir/deadline" ]] || echo $(($(date +%s) + budget)) > "$dir/deadline"
read -r deadline < "$dir/deadline"
while true; do
    remaining=$((deadline - $(date +%s)))
    ((remaining > 0)) || remaining=0
    echo "$remaining" > "$dir/remaining_secs.tmp"
    chmod 644 "$dir/remaining_secs.tmp"
    mv "$dir/remaining_secs.tmp" "$dir/remaining_secs"
    ((remaining > 0)) || exit 0
    sleep 1
done
