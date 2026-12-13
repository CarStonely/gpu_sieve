#!/bin/bash
# Follow-up to run_cudasieve_timing.sh: two more CUDASieve runs at 10^13 after one of the first three
# returned a wrong count at the moment Windows logged an NVIDIA driver error.  Every raw output line and
# exit code is kept in results/cudasieve_raw_lines.log, and the driver events of the window are listed.
cd "$(dirname "$0")/.."
log=results/cudasieve_repeat_run.log
start=$(date '+%Y-%m-%d %H:%M')
{
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') start"
  powershell -NoProfile -ExecutionPolicy Bypass -File tools/gpu_users.ps1
  python benchmarks/bench_cudasieve.py time 10000000000000 2 0
  python benchmarks/bench_cudasieve.py ours 10000000000000 2
  echo "=== driver events since $start"
  powershell -NoProfile -ExecutionPolicy Bypass -File tools/gpu_event_detail.ps1 "$start" "$(date -d '+1 day' '+%Y-%m-%d %H:%M')"
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') end"
} > "$log" 2>&1
echo "exit=$?"
