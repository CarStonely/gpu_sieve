#!/bin/sh
# Try the two runner scripts with stand-ins for python and nvidia-smi, so that no real test runs.
# Usage: sh tools/test_runner_scripts.sh tools        (from research/verify; takes a few seconds)
# Each line of the output starts with ok or WRONG; the exit status is 1 if any line is WRONG.
# FAIL_ON names a script the stand-in python fails on; WRONG_COUNT=1 makes the 10^15 run print a wrong count.
scripts=$1
work=$(mktemp -d)
mkdir -p "$work/bin" "$work/research/verify/results" "$work/research/verify/tools"
cp "$scripts/run_release_suite.sh" "$scripts/run_long_tests.sh" "$work/research/verify/tools/"
cat > "$work/bin/python" <<'EOF'
#!/bin/sh
case "$*" in
    *gpu_sieve5.py*)
        if [ "$WRONG_COUNT" = "1" ]; then count=29844570422668; else count=29844570422669; fi
        echo "GPUv5   N=1000000000000000 primes=$count time=1.000s  (stand-in)"
        exit 0 ;;
esac
if [ -n "$FAIL_ON" ]; then
    case "$*" in *"$FAIL_ON"*) echo "stand-in: 1 mismatches"; exit 1 ;; esac
fi
echo "stand-in: 0 mismatches"
exit 0
EOF
cat > "$work/bin/nvidia-smi" <<'EOF'
#!/bin/sh
echo "40, 0 %, 500 MiB"
EOF
chmod +x "$work/bin/python" "$work/bin/nvidia-smi"
PATH="$work/bin:$PATH"; export PATH
FAIL_ON=""; WRONG_COUNT=0; export FAIL_ON WRONG_COUNT
cd "$work/research/verify" || exit 2
bad=0
try() {
    label=$1; script=$2; want=$3
    sh "tools/$script" > "../out.txt" 2>&1
    got=$?
    if [ "$got" -eq "$want" ]; then verdict=ok; else verdict=WRONG; bad=$((bad + 1)); fi
    echo "$verdict | $label | exit status $got (expected $want) | $(tail -1 ../out.txt)"
}
FAIL_ON=""                        try "suite, all pass"                 run_release_suite.sh 0
FAIL_ON="test_components.py"      try "suite, T08 fails"                run_release_suite.sh 1
FAIL_ON="test_residue_classes.py" try "suite, last test fails"          run_release_suite.sh 1
FAIL_ON=""                        try "long tests, all pass"            run_long_tests.sh 0
FAIL_ON="run_soak.py"             try "long tests, soak fails"          run_long_tests.sh 1
FAIL_ON="" WRONG_COUNT=1          try "long tests, wrong 10^15 count"   run_long_tests.sh 1
rm -rf "$work"
if [ "$bad" -ne 0 ]; then
    exit 1
fi
exit 0
