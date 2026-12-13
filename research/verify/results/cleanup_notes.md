# From revision 76067142da67bc0b to f9a26ec131d33507

Revision `76067142da67bc0b` was tested completely on 7 December 2026 but never published.
Revision `f9a26ec131d33507` replaces it. This note says what changed, in the order it was done, and
what evidence there is for each step. The full source difference is `cleanup.diff`; the previous
file is kept as `gpu_sieve5_release_76067142.py`. Every test was run again on the new revision
(`TEST_SUMMARY.md`).

## 1. Readability, with identical machine code

The Python host was reorganised and the kernel text reformatted, without changing what is
compiled:

- `count_primes` was one long function. Its table building moved into `_medium_tables`,
  `_plan_batches` and `_bucket_tables`; its signature, its error order and the printed output are
  unchanged.
- No line is longer than 100 characters (57 were).
- Cryptic names in the kernels were replaced: `gt` -> `wheel_tab`, `c` -> `hits`, `sg` -> `gaps`,
  `kk` -> `k_safe`, `st` -> `state`, `wi` -> `pos`, `Gb` -> `first_bit`, `T` -> `threads`,
  `NW` -> `warps`, `nd` -> `next_desc`, `tw` -> `walk_trips`, `r4` -> `rec`, `pb` -> `pattern`,
  `P` -> `period`, `adv` -> `advance`, `rem64` -> `left`.
- The two library names became named constants, and the header no longer mentions files that are
  not part of the repository.

Evidence: NVRTC compiles the kernels of this intermediate file to exactly the bytes of the
previous release (`cleanup_cubin_identity.txt`, first comparison: 60,352 bytes, same hash).

## 2. The sieve kernel split into functions (machine code changes)

The 300-line `sieve` kernel became a short kernel that calls `stamp_patterns`, `apply_bucket`,
`run_start`, `run_rounds`, `mark_run`, `mark_shared`, `mark_walk` and `count_survivors`. All are
force-inlined, but the compiler orders the code differently, so the machine code is no longer
identical (`cleanup_cubin_identity.txt`, second comparison). From here on the evidence is the test
suite and no longer byte identity.

Speed, old machine code against new, run alternately in one process (`cleanup_ab_speed.txt`):

| N | Rounds | Old, median s | New, median s | New / old |
|---|---|---|---|---|
| 10^12 | 10 | 0.924 | 0.913 | 0.99 |
| 10^13 | 5 | 12.81 | 12.02 | 0.94 |
| 10^14 | 2 | 173.2 | 173.7 | 1.00 |

The PC was in use during this comparison, so the absolute times are about 13% above the idle
figures; the comparison itself is fair because the two programs alternate. The file timed there
(`0560938eeaec81bd`) differs from the released one only in Python text; their compiled kernels are
identical.

## 3. Fixes that came out of the proof review (`proof_review.md`)

- Settings are checked to be integers. Before, `large=float("nan")` through the Python interface
  silently dropped every sieving prime above the pattern primes and returned a wrong count.
- A thread of `bucket_scatter` that has no prime no longer reads the last prime's state.
- `Gpu` refuses a chunk that would span 2^30 numbers or more.
- Two comments that described the bucket state and buffer inaccurately were reworded.

## 4. Explicit release of GPU resources

The previous release never destroyed its NVRTC compiler programs and never unloaded its CUDA
modules. One `Gpu` serves any number of counts, so normal use was not affected, but creating many
`Gpu` objects in one process leaked: 62 MB of process memory and 8 MB of GPU memory over 130
creations (`lifecycle_probe.txt`). Now:

- the compiler program is destroyed as soon as the machine code has been copied out, also when
  compilation fails;
- `Gpu.close()` unloads the module (after waiting for queued kernels); `with Gpu(...) as gpu:`
  and dropping the last reference do the same; a failed construction unloads what it had loaded;
- a closed `Gpu` refuses to launch with a clear error;
- the command line releases the module on the way out.

Test T17 (`tools/test_lifecycle.py`) covers this: 150 create/count/release cycles in three
shapes, 80 failing constructions, and the semantics of `close()`. Memory stays flat.

## 5. The header

The measured timings were removed from the program's header comment. They are in the README and
the benchmark summary, so the program file no longer has to change when a timing is repeated.

## Tests that changed with the program

- The tests that build modified kernels (`oracle.py`, `residue.py`, `window.py`,
  `test_negative_controls.py`) and the source map follow the new names and the new argument
  position of `first_seg`.
- T08: C1 no longer looks for a constant that was removed; C5 fails if the sharp bounds of Lemma 3
  are exceeded; C6 checks that primes sharing a work item are within a factor of 10.
- T09: 11 non-integer settings must be refused, 4 integer-like ones accepted, one oversized chunk
  refused.
- New: T16 (primes per residue class) and T17 (lifecycle).
