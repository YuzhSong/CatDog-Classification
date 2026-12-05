#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-python}"
mkdir -p outputs/queue
pid_file=outputs/queue/queue.pid
if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
  printf 'Queue process is already running (PID %s).\n' "$(cat "$pid_file")" >&2
  exit 1
fi
log_file="outputs/queue/$(date +%Y%m%d-%H%M%S).log"
nohup "$python_bin" -u project.py suite "$@" >"$log_file" 2>&1 < /dev/null &
queue_pid=$!
printf '%s\n' "$queue_pid" > "$pid_file"
printf '%s\n' "$log_file" > outputs/queue/latest_log.txt
printf 'Started PID %s\nLog: %s\n' "$queue_pid" "$log_file"
