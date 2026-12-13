#!/bin/sh
# Correctness suite on the frozen release, one test after another. Run from research/verify.
# Usage: sh tools/run_release_suite.sh        (logs go to results/<test>_run.log)
# Every test is run even if an earlier one failed. The exit status is 0 only if every test exited
# with 0, and 1 otherwise.
total=0
failed=0
run() {
    name=$1; shift
    start=$(date +%s)
    python "$@" > "results/${name}_run.log" 2>&1
    code=$?
    total=$((total + 1))
    if [ "$code" -ne 0 ]; then
        failed=$((failed + 1))
    fi
    echo "$name exit $code after $(( $(date +%s) - start )) s: $(tail -1 results/${name}_run.log | cut -c1-200)"
}
run T04 tools/test_boundaries.py
run T08 tools/test_components.py
run T09 tools/test_integer_bounds.py
run T17 tools/test_lifecycle.py
run NC tools/test_negative_controls.py
run T05 tools/test_bitmap_oracle.py exhaustive paths large
run T05b tools/test_window.py validate high
run T03 tools/test_randomized_counts.py
run T06 tools/test_config_invariance.py
run T02 tools/test_small_prefixes.py
run T01 tools/test_known_counts.py
run T10 tools/test_determinism.py
run T16 tools/test_residue_classes.py small full control
echo "suite finished $(date +%H:%M:%S): $failed of $total tests failed"
if [ "$failed" -ne 0 ]; then
    exit 1
fi
exit 0
