#!/bin/sh
# T12 and T13 in one go. Run from research/verify with nothing else using the GPU or the CPU.
# Usage: sh tools/run_timing.sh
echo "start $(date +%H:%M:%S)"
python benchmarks/bench_release.py 1000000000000 15 > results/T12_1e12_run.log 2>&1; echo "1e12 exit $?"
python benchmarks/bench_release.py 10000000000000 10 > results/T12_1e13_run.log 2>&1; echo "1e13 exit $?"
python benchmarks/bench_release.py 100000000000000 3 > results/T12_1e14_run.log 2>&1; echo "1e14 exit $?"
python benchmarks/bench_competitors.py run 1000000000000 5 10 > results/T13_1e12_run.log 2>&1; echo "competitors 1e12 exit $?"
python benchmarks/bench_competitors.py run 10000000000000 3 10 > results/T13_1e13_run.log 2>&1; echo "competitors 1e13 exit $?"
python benchmarks/bench_competitors.py run 100000000000000 0 10 > results/T13_1e14_run.log 2>&1; echo "competitors 1e14 exit $?"
python benchmarks/bench_summary.py > results/T12_summary_run.log 2>&1; echo "summary exit $?"
python benchmarks/bench_competitors.py report > results/T13_report_run.log 2>&1; echo "report exit $?"
echo "end $(date +%H:%M:%S)"
