#!/bin/sh
# CPU reference values for test T16 (primes per residue class modulo 120). Run from research/verify.
# Usage: sh tools/run_residue_reference.sh [processes]
# About an hour on 8 cores for 10^12. Results go to results/residue_reference.json.
procs=${1:-12}
for n in 10000000000 100000000000 1000000000000; do
    python tools/residue_ref.py $n $procs > "results/residue_reference_$n.txt" 2>> results/residue_reference_run.log
    echo "N=$n exit $? $(tail -1 results/residue_reference_$n.txt)" >> results/residue_reference_run.log
done
echo "finished $(date +%H:%M:%S)" >> results/residue_reference_run.log
