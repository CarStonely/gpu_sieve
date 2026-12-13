#!/bin/sh
# Speed of the cleaned program against the previous release's machine code, interleaved in one
# process per bound.  Run from research/verify:  sh benchmarks/run_ab_cleanup.sh
# old = work/stage1_gpu_sieve5.py (same compiled kernels as release 76067142da67bc0b)
# new = work/gpu_sieve5.py
set -e
out=results/cleanup_ab_speed.txt
: > "$out"
for spec in "1000000000000 10" "10000000000000 5" "100000000000000 2"; do
    set -- $spec
    python benchmarks/ab_speed.py work/stage1_gpu_sieve5.py work/gpu_sieve5.py "$1" "$2" old new >> "$out" 2>&1
done
tail -n 40 "$out"
