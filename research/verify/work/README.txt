Intermediate copies of gpu_sieve5.py that result files refer to. None of them is the release;
do not use them. The release is gpu_sieve5.py in the repository root.

stage1_gpu_sieve5.py     After the first clean-up stage. Its compiled kernels are byte-identical to
                         those of the previous revision 76067142da67bc0b
                         (results/cleanup_cubin_identity.txt). It is "old" in the speed comparison
                         results/cleanup_ab_speed.txt (benchmarks/run_ab_cleanup.sh).
ab_new_0560938e.py       "new" in that speed comparison: the release's kernels, before the
                         Python-only change that releases GPU resources.
before_release_patch.py  The program immediately before that change (results/cleanup_notes.md,
                         section 4).
