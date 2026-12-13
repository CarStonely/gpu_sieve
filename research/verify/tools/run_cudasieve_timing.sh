#!/bin/bash
# T13 addition: CUDASieve and gpu_sieve5.py timed back-to-back in one session.
# gpu_sieve5.py runs before and after CUDASieve at each N, so both saw the same machine state.
# Usage: bash run_cudasieve_timing.sh      (from anywhere; needs Docker Desktop running)
cd "$(dirname "$0")/.."
log=results/cudasieve_timing_run.log
{
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') start"
  powershell -NoProfile -ExecutionPolicy Bypass -File tools/gpu_users.ps1
  python benchmarks/bench_cudasieve.py ours 1000000000000 5
  python benchmarks/bench_cudasieve.py time 1000000000000 5 5
  python benchmarks/bench_cudasieve.py ours 1000000000000 5
  python benchmarks/bench_cudasieve.py ours 10000000000000 2
  python benchmarks/bench_cudasieve.py time 10000000000000 2 1
  python benchmarks/bench_cudasieve.py ours 10000000000000 2
  powershell -NoProfile -ExecutionPolicy Bypass -File tools/gpu_users.ps1
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') end"
} > "$log" 2>&1
echo "exit=$?"
