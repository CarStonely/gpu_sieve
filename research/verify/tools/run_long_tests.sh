#!/bin/sh
# The long tests that are not part of run_release_suite.sh, one after another. Run from research/verify.
# Usage: SANITIZER_DIR=<folder with compute-sanitizer.exe> sh tools/run_long_tests.sh
# None of these is a timing measurement; the PC may be in light use while they run.
# Every step is run even if an earlier one failed. The exit status is 0 only if every step exited
# with 0 and the plain run at 10^15 printed the published count, and 1 otherwise.
PI_1E15=29844570422669      # number of primes below 10^15
total=0
failed=0
step() {
    name=$1; shift
    start=$(date +%s)
    "$@" > "results/${name}_run.log" 2>&1
    code=$?
    total=$((total + 1))
    if [ "$code" -ne 0 ]; then
        failed=$((failed + 1))
    fi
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
code=$?
echo "exit $code finished $(date '+%Y-%m-%d %H:%M:%S')" >> results/full_run_1e15_run.log
total=$((total + 1))
if [ "$code" -ne 0 ] || ! grep -q "primes=${PI_1E15} " results/full_run_1e15_run.log; then
    failed=$((failed + 1))
    echo "full 10^15 run FAILED (exit $code; expected primes=${PI_1E15})"
fi
echo "full 10^15 run: $(grep primes= results/full_run_1e15_run.log | cut -c1-120)"
echo "end $(date +%H:%M:%S): $failed of $total steps failed"
if [ "$failed" -ne 0 ]; then
    exit 1
fi
exit 0
