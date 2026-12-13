#!/bin/sh
# The long tests that are not part of run_release_suite.sh, one after another. Run from research/verify.
# Usage: SANITIZER_DIR=<folder with compute-sanitizer.exe> sh tools/run_long_tests.sh
# None of these is a timing measurement; the PC may be in light use while they run.
step() {
    name=$1; shift
    start=$(date +%s)
    "$@" > "results/${name}_run.log" 2>&1
    code=$?
    echo "$name exit $code after $(( $(date +%s) - start )) s: $(tail -1 results/${name}_run.log | cut -c1-200)"
}
echo "start $(date +%H:%M:%S)"
step T07_calibration python tools/run_sanitizer.py calibrate
step T07 python tools/run_sanitizer.py all
step T11 python tools/run_soak.py 45
step T16_published15 python tools/test_residue_classes.py published15
# A plain run of the unmodified program at the top of the supported range, in a fresh process.
echo "started $(date '+%Y-%m-%d %H:%M:%S')" > results/full_run_1e15_run.log
nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used --format=csv,noheader >> results/full_run_1e15_run.log
python ../../gpu_sieve5.py 1e15 >> results/full_run_1e15_run.log 2>&1
echo "exit $? finished $(date '+%Y-%m-%d %H:%M:%S')" >> results/full_run_1e15_run.log
echo "full 10^15 run: $(grep primes= results/full_run_1e15_run.log | cut -c1-120)"
echo "end $(date +%H:%M:%S)"
