# Second check of the correctness argument

Date: 7 December 2026. Reviewed text: `docs/CORRECTNESS_PROOF.md` as generated for working
revision `589756c95e57a6d0` of `gpu_sieve5.py` (the cleaned-up program, before the changes listed
below). The released revision contains the changes that came out of this review, and every test
was run again on it; `results/test_summary.md` names the revision of every result.

## How it was done

Three separate passes, each over one part of the argument. Each pass started from the document
and the source alone, compared the text with the code line by line, and built its own CPU model
of its part of the kernel to compare with brute force. This was not a review by an independent
party, and nobody other than the author has reviewed the argument.

| Pass | Sections | Own checks (CPU only, no GPU) |
|---|---|---|
| A | 0-4, 5.1, 6, 10 and the host code | wheel tables; bit formula; division by reciprocal for 85 divisors at every quotient boundary; all 8 pattern tables rebuilt (18,042,320 bits); a line-by-line model of the pattern stamp on 189 chunk/setting cases; a model of the whole count for every N up to 800 (36,120 cases) and 7,564 boundary cases; the bound parser |
| B | 5.2 and the medium-prime parts of 7 and 8 | a model of `setup`, `run_start`, `run_rounds`, `mark_run`, `mark_shared`, `mark_walk` and the item dispatch with explicit 32-bit wrap-around, using the program's own item tables: about 193,000 chunk runs against brute force, including complete tables at 10^15, every alignment of single items, the largest primes the guards admit and every 32-bit wrap logged |
| C | 5.3 and the large-prime parts of 7 and 8 | a model of `bucket_count`, `bucket_scatter` and the host set-up with every possible wrap asserted: about 3,400 complete runs (all batches, all primes) against brute force, plus samples at 10^15 including the first, middle and last batches and the smallest prime the guard admits |

Every model agreed with brute force in every case. No pass found an integer input or integer
setting for which the program returns a wrong count or writes outside a buffer.

The passes could not check anything on the GPU: that the compiled kernels behave like the
source, real atomics, barriers and shuffles. That remains with the tests (T05, T07, T08, T10, T16).

## Findings and what was done

### Defects in the program

1. A setting that is not an integer could give a wrong count (found by passes A and B). This
   was a real defect.
   `count_primes(gpu, n, large=float("nan"))` was accepted. Both comparisons that split the
   sieving primes into medium and large are false for NaN, so every prime above the pattern
   primes was dropped and composites were counted. Confirmed on the GPU with release
   `76067142da67bc0b`: 13,912 instead of 9,592 below 10^5, and 138,759 instead of 78,498 below
   10^6. Not reachable from the command line (it accepts integers only) and not with any integer
   setting. To fix it, `batch`, `groups`, `large`, `t1`, `t2` and `walk` now go through
   `operator.index` like `n`; a float, NaN, infinity or text raises TypeError. T09 now has
   11 such cases and 4 integer-like ones (NumPy integers), which must still work.

2. `bucket_scatter` contained an unsynchronised read (found by pass C). It was harmless and has
   been removed. Threads
   beyond the end of the list of large primes read the last prime's state word while its owner
   could be writing the new state. They never use the value (they are switched off and store
   nothing), so no result could depend on it, but the proof's sentence "each prime's state is
   read and written only by its own thread" was untrue. Such a thread no longer reads
   the array. The sanitizer's race check covers shared memory only and could not have seen this.

3. A 32-bit product was protected only by the hardware (found by passes B and C). The overflow
   could not be reached.
   `4 * (offset in chunk)` in `bucket_scatter` needs a chunk span below 2^30. With medium primes
   present a host guard implies that; without them (for example `large=0`) only the GPU's
   refusal of a 35 MB shared-memory chunk did. `Gpu` now refuses a chunk whose span would
   reach 2^30 (more than 8,947,848 words) before compiling, and T09 has one more case for this.

4. Two comments were inaccurate (found by pass C). One said the stored multiplier includes the
   distance dm; one said the buckets waste no space where the buffer is an upper bound. Reworded.

### Gaps in the argument (the statements were true, the reasoning was incomplete)

5. Lemma 7 did not show that word indices cannot wrap around 2^32 and fall back inside the chunk.
   It now does, using a property it had never stated, namely that the primes of one work item are consecutive
   primes, so the largest is less than 10 times the smallest. Component test C6 now checks that
   for every 32 (and 4) consecutive primes from 17 to isqrt(10^15); the largest ratios are
   9.588 and 1.706.
6. Lemma 7 said the number of rounds is "more than" needed; it is "at least" (pass B found a
   case with no slack at all). Corrected; the code was right.
7. Lemma 8: the bound on the stored multiplier needed two facts that were not written down (the
   bucket kernels always walk a whole batch, and the last chunk starts below N). Added.
8. Lemma 9: the statement is now per block of primes and chunk, which is what `bucket_scan`
   needs; why lane 0 holds the smallest prime and how the trip counts follow from Lemma 3 is
   written out.
9. Lemma 10 and Lemma 5 relied on lines that no reference covered (the phase calls and barriers
   in the sieve kernel, the zeroed total, the launch arguments). New references added.
10. Lemma 11 was stated for every number in a chunk but only holds below N. Restricted to n < N,
    which is all Lemma 12 uses. Its large-prime case contained a vacuous alternative; simplified.
11. Lemma 2b now says why every prime is in exactly one class (the cut-off is an integer) and why
    removing "everything up to the largest pattern prime" removes exactly the pattern primes.
12. Section 7 now covers the `prep` kernel and says exactly who reads and writes a prime's state.
13. Section 1 said unsupported settings are refused; `batch` and `groups` are clamped instead.
    Corrected. Zero or negative `groups` becomes 1, so the first pattern group is always used,
    which the large-prime path relies on.

### Statements about the evidence

14. The proof said component test C5 "checks exhaustively" the sharp numbers of Lemma 3 (+7 and
    18), but the test only failed for the looser numbers the code needs. The sharp numbers are
    true (two passes recomputed them); C5 now fails if they are exceeded.
15. Lemma 4 said the all-values division check compares "against exact integers"; that part
    compares against the GPU's own integer division. Corrected.
16. In the staging copy that was checked, the stored test results belonged to an earlier
    working revision, and component test C1 still looked for a constant that the clean-up had
    removed. Both were artefacts of work in progress. The test was fixed and all tests were run
    again on the released file.

### Assumptions added to section 9

Little-endian host; the CUDA built-ins `__umulhi`, `__funnelshift_r`, `__popc`; the device's
64-bit division; the field order of `uint4`; `torch.cuda.synchronize()` waiting for kernels
launched through the driver.

### Small corrections

Line ranges in the source map ended one line into the next function or before a closing brace;
the tool now ends a function at its brace. An inequality in Lemma 4 is not strict at x = 0. The
"64-bit quantities below 2^63" sentence ignored the square of the unused-slot marker, which is
unsigned and below 2^64. Pattern primes are used even above isqrt(N). The name "j" was used for
two different things in Lemma 7.

## What this check does not establish

It is a careful second reading with separately built models. It is neither a certification nor
an independent review. The argument is still not machine-checked, and the passes did not run the
GPU. The tests that compare complete results with independent programs
(T01-T06, T16) remain the main evidence that the compiled program does what the argument says.

## Change made after the check

Besides the corrections above, one further change was made after the passes had read the
program. The compiler program and the loaded module are now released explicitly (`Gpu.close()`,
use as a context manager, and a guard that refuses to launch on a closed object; see
`results/cleanup_notes.md`, section 4). That change is in the Python part only. The kernel source
text (the `KERNEL` string) is the same, line for line, before and after it, and no arithmetic the
argument is about is involved, so it was not checked again in this way. It is covered by test T17 and
by the complete rerun of all tests on the released file.
