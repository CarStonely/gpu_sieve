# Verification report for gpu_sieve5.py

Release revision `f9a26ec131d33507` (first 16 hex digits of the file's SHA-256), tested on
8 December 2026 on one PC: RTX 3070 Ti 8 GB, driver 577.00, i9-11900K, Windows 10, Python 3.14,
PyTorch 2.11.0+cu128.

## Result

`python gpu_sieve5.py N` prints the number of primes below N (N itself is not counted) for any
whole number 0 <= N <= 10^15.

Every correctness test passed on the release with zero mismatches (`results/TEST_SUMMARY.md`).
Two qualifications apply and are explained below. The timing table was measured on the previous
revision, and one stage of one test ended with an error in the test script after its
comparisons had passed.

## Tests on the release

| Test | What was compared | Comparisons | Mismatches |
|---|---|---|---|
| T01 | 14 bounds from 10 to 10^14 against published values, 46 fresh-process runs | 60 | 0 |
| T02 | Every bound 0..20,000 (0..10,000 for three other chunk sizes) against a plain sieve | 50,022 | 0 |
| T03 | Seeded random bounds up to 10^14 against a plain sieve, primecount and primesieve | 1,348 | 0 |
| T04 | Bounds around every structural boundary | 1,399 | 0 |
| T05 | GPU bitmap against a CPU sieve, bit for bit: 49,733 whole chunks, 9,732,355,068 bits, 0 false positives, 0 false negatives | 49,797 | 0 |
| T05 above 10^14 | Windowed counts and 67 chunk bitmaps (51 million bits) up to 10^15 | 91 | 0 |
| T06 | 15 chunk/thread shapes x 22 settings against primecount | 9,208 | 0 |
| T07 | compute-sanitizer memcheck, racecheck, initcheck, synccheck over 11 workloads, plus a sizing run | 43 + 4 | 0 findings |
| T08 | Seven component tests: wheel tables, division, patterns, start positions, loop bounds, dispatch, buckets | 10 | 0 |
| T09 | Exact parsing, refusals, limits, non-integer settings | 4,146 | 0 |
| T10 | Identical counts and bitmap hashes from run to run | 72 | 0 |
| T11 | 45-minute soak in one process, 10,184 iterations; process memory 644 MB at the start, 645 MB at the end | 10,591 | 0 |
| T16 | Primes per residue class modulo 120 against an independent CPU sieve (stages small, full, control) | 87,940 | 0 |
| T16 at 10^15 | Classes modulo 4 against OEIS A091098/A091099; see the note below | 2 | 0 |
| T17 | 150 create/count/release cycles, 80 failing constructions, `close()` semantics; memory flat (run twice) | 28 | 0 |
| Negative controls | Eight deliberately broken variants must be caught | 8 | 0 (all caught) |
| Full run | `python gpu_sieve5.py 1e15` returned 29,844,570,422,669, the published value (44.8 minutes) | 1 | 0 |

In the T16 run at 10^15, both class counts matched the published values and are recorded in
the raw results (`results/raw_results.csv.xz`). The test script failed afterwards, because its last step asks
primecount for the total and primecount did not start. This was a Windows error when launching
the program and did not involve a wrong number. The PC had gone to sleep for 11.5 hours in the
middle of this run and resumed it afterwards. The stage was not repeated. The two class counts
and the prime 2 add up to the published pi(10^15), and the plain 10^15 run that followed was
uninterrupted and correct. `results/T16_published15_note.txt` has the details.

## Checklist from the plan

| Item | Status | Evidence |
|---|---|---|
| Known counts through 10^14 match | Done | T01, and the full run at 10^15 (`results/full_run_1e15.txt`). |
| Exhaustive small prefixes and randomized independent tests pass | Done | T02, T03. |
| Boundary and bitmap oracle tests have no mismatches | Done | T04, T05. |
| All legal configurations agree with independent references | Done | T06. |
| Sanitizer campaign has no unexplained findings | Done, with a limit | T07. racecheck is very slow and only saw bounds up to 2 * 10^8 with small batches; it also covers shared memory only. |
| Component invariants and integer limits are documented and tested | Done | T08, T09, `docs/SUPPORTED_RANGE.md`. |
| Repeated runs and soak tests produce exact counts | Done | T10, T11, T17. |
| 11.3 s benchmark is reproduced or corrected, with raw timing samples | Done on the previous revision | "Timing" below. |
| Competitor comparisons use equivalent work and documented hardware | Mostly, on the previous revision | primesieve, primecount and CUDASieve on the same PC. CUDASieve ran in a Linux container. LingSieve was not run. |
| Mathematical proof is mapped to the actual frozen implementation | Done as an informal argument | `docs/CORRECTNESS_PROOF.md`, 38 source ranges of the released file. Checked a second time against the code (`results/proof_review.md`). It has not been machine-checked or reviewed by anyone other than the author. |
| Independent build and reproduction instructions are available | Instructions and package done; reproduction not done | `docs/REPRODUCIBILITY.md`, `MANIFEST.txt`. |

## Timing

These figures were measured on 7 December 2026 with the previous revision,
`76067142da67bc0b`, and were not measured again on the release. The GPU was otherwise idle, the
count of every run was checked, and no run was removed. All times are in seconds.

| N | Clock | Runs | Median | Min | Max | IQR |
|---|---|---|---|---|---|---|
| 10^12 | counting call, warm process | 15 | 0.848 | 0.847 | 0.852 | 0.001 |
| 10^12 | counting call, as printed by a fresh process | 15 | 0.865 | 0.859 | 0.882 | 0.007 |
| 10^12 | process start to exit | 15 | 3.696 | 3.674 | 3.828 | 0.020 |
| 10^12 | GPU kernels only (events) | 15 | 0.828 | 0.828 | 0.828 | 0.000 |
| 10^13 | counting call, warm process | 10 | 11.242 | 11.241 | 11.246 | 0.001 |
| 10^13 | counting call, as printed by a fresh process | 10 | 11.206 | 11.195 | 11.211 | 0.009 |
| 10^13 | process start to exit | 10 | 14.040 | 14.022 | 14.048 | 0.006 |
| 10^13 | GPU kernels only (events) | 10 | 11.256 | 11.253 | 11.282 | 0.005 |
| 10^14 | counting call, warm process | 3 | 151.764 | 151.761 | 151.936 | 0.087 |
| 10^14 | counting call, as printed by a fresh process | 3 | 151.957 | 151.808 | 152.000 | 0.096 |
| 10^14 | process start to exit | 3 | 154.826 | 154.693 | 154.845 | 0.076 |
| 10^14 | GPU kernels only (events) | 3 | 152.309 | 152.290 | 152.311 | 0.011 |

The release differs from that revision in its kernels (the sieve kernel was split into
functions and one unused read was removed), so its machine code is different. To justify
quoting the earlier figures, the two were timed against each other, alternating in one session
on 8 December (`results/cleanup_ab_speed.txt`).

| N | Rounds | Median, previous revision's machine code | Median, release's kernels | Ratio |
|---|---|---|---|---|
| 10^12 | 10 | 0.924 | 0.913 | 0.99 |
| 10^13 | 5 | 12.81 | 12.02 | 0.94 |
| 10^14 | 2 | 173.2 | 173.7 | 1.00 |

The desktop was in use during that session, so its absolute times are slower and noisier than
those in the idle table, and the ratio at 10^13 is within that noise. The comparison supports
the statement that the release is no slower. It does not provide new timing figures. The file
timed in that session has the release's kernels but precedes the Python-only change that
releases GPU resources, which does not run during a count.

The figure of 11.3 s quoted earlier in the project is a repeatable time for the counting call.
All 30 counting-call samples at 10^13 lay between 11.195 and 11.320 s. The time from typing the
command to seeing the answer is longer, 14.04 s, because about 2.8 s are spent starting Python,
importing PyTorch, compiling the kernels and running a small warm-up. The three clocks come
from separate runs and are reported side by side without subtracting one from another. Only
three runs per clock were made at 10^14. The 10^15 run (2,687 s) is a single run during which
the GPU was not checked to be idle, and it should not be read as a benchmark.

Samples, temperatures and clocks: `results/benchmark_runs.csv`, `results/benchmark_summary.md`,
`results/hardware.json`.

## Same-machine comparison

Also measured with the previous revision, on 7 December.

| N | gpu_sieve5.py, process start to exit | gpu_sieve5.py, counting call | primesieve 12.18, 16 threads | primecount 9.1 (different method) |
|---|---|---|---|---|
| 10^12 | 3.70 s | 0.85 s | 17.80 s | 0.03 s |
| 10^13 | 14.04 s | 11.24 s | 210.2 s | 0.03 s |
| 10^14 | 154.8 s | 151.8 s | not run | 0.04 s |

primecount does not sieve. It computes the count by a combinatorial formula and is much faster
than any sieve for this question, and it is included in the table for reference.

### Another GPU sieve: CUDASieve

CUDASieve (commit 53433f4, the newest) was built unmodified and run on the same card. It is a
Linux program, so it ran in a Linux container that reaches the GPU through Docker Desktop's WSL2
layer; gpu_sieve5.py ran natively on Windows in the same session, before and after it. Medians
in seconds; only runs with a correct count are included.

| N | CUDASieve, process start to exit | CUDASieve, one count call | gpu_sieve5.py, process start to exit | gpu_sieve5.py, counting call |
|---|---|---|---|---|
| 10^12 | 29.5 (5 runs) | 29.3 (5 runs) | 4.17 (10 runs) | 0.95 (10 runs) |
| 10^13 | 1,187 (3 runs) | 1,192 (1 run) | 14.7 (6 runs) | 11.2 (6 runs) |

- On this PC as configured, gpu_sieve5.py's counting call was about 30 times faster at 10^12 and
  about 100 times faster at 10^13; from process start to exit, about 7 and about 80 times.
- The desktop was not idle in this session, so gpu_sieve5.py's same-session figures are slightly
  slower and noisier than the idle-machine figures above.
- CUDASieve's counts matched primecount on 43 of 43 check ranges and on 15 of 16 timed runs.
  One of its six runs at 10^13 returned a wrong count (150,187,242,774) without any error
  message, within two seconds of an NVIDIA driver error in the Windows log. Its cause was not
  determined, and two repeat runs were correct. No run of gpu_sieve5.py was affected.
- Three probes put the cost of the container layer at a few percent for the kind of work
  CUDASieve does. They do not cover Windows against a native Linux installation. CUDASieve
  ran 2.4 to 4.3 times slower here than the figures its README gives for a GTX 1080 under Linux
  in 2016, and the reason was not established. The table is therefore a statement about this PC,
  not about CUDASieve on Linux.
- CUDASieve's normal (non-silent) mode did not terminate in the container, so it was run in
  silent mode and timed from outside.

LingSieve was not run (available only as an executable, which was not downloaded). One other GPU
sieve on one machine is not enough for a claim about being the fastest GPU sieve. Details:
`results/competitors.md`, `cudasieve/COMPARISON_NOTES.md`.

## What was found and changed during the work

Before the previous revision:

1. The bound used to be parsed through a floating-point number. That was exact for every whole
   number up to 2^53, so no result inside the supported range was ever wrong. The bound is now
   converted exactly, and anything that is not a whole number from 0 to 10^15 is refused.
2. Two size checks were weaker than the code needs. Neither could be reached with default
   settings, and both are now exact.
3. Internal checks were `assert` statements, which Python drops under `-O`. They are now
   explicit errors with a message that says which setting to change.
4. Illegal chunk sizes and thread counts failed with incidental errors. They are now refused
   with a clear message.
5. One of the tests was wrong. The first negative control for the division routine was too weak
   to notice the fault it injected. It was widened and then caught the fault. The failed first
   attempt is kept in the raw results.

Between the previous revision and the release (`results/cleanup_notes.md`, `results/cleanup.diff`,
`CHANGELOG.md`):

6. A non-integer setting could give a wrong count. The second check of the correctness argument
   found that a tuning setting passed as a floating-point NaN through the Python interface was
   accepted and silently dropped most sieving primes, giving 13,912 primes below 10^5 where
   there are 9,592. It could not be triggered from the command line or with any integer
   setting. Settings are now required to be integers, and T09 tests this.
7. The scatter kernel contained an unsynchronised read of a value that was never used. No
   result could depend on it, but the argument stated that no such read occurs. The read was
   removed.
8. One 32-bit product was protected only by the GPU refusing an oversized chunk. It now has its
   own check.
9. Compiled kernels were never released. Creating the sieve object 150 times in one process
   grew it by 62 MB of host memory and 8 MB of GPU memory (`results/lifecycle_probe.txt`). A
   normal run creates the object once, so no run was affected. The compiler program and the
   module are now released explicitly, and T17 tests this.
10. The program was reformatted for readability and the sieve kernel was split into functions.
    The first stage left the machine code byte-identical (`results/cleanup_cubin_identity.txt`).
    The second stage changed it, and every test was therefore run again.

No test, at any time, showed a wrong count for an integer bound with integer settings.

## What is not established

- The results have not been reproduced independently. Everything was measured by one party on
  one PC.
- The timings were not repeated on the release (see "Timing").
- The program has not been formally proven correct. The correctness document is an informal
  argument that nobody other than the author has reviewed. Its assumptions (compiler, hardware,
  CUDA semantics, NumPy/PyTorch) are listed in it.
- The program has not been shown to be the fastest GPU sieve. One other GPU sieve (CUDASieve)
  was run, in a Linux container
  on a Windows host, where it was slower than its own published figures for an older card.
  LingSieve was not run, and nothing was run on a native Linux system.
- Coverage at the top of the range is thin. Between 10^14 and 10^15 there are two full runs
  to 10^15 on the release (one plain, one counted by class and interrupted by the PC sleeping),
  79 windowed count checks and 67 chunk bitmaps.
- racecheck was run only at small bounds and covers shared memory only. The other three
  sanitizer tools include an unchanged default run at 10^12.
- The program was tested on one GPU model with one driver under Windows. Its behaviour on other
  cards follows from the argument but has not been tested.
- The soak test lasted 45 minutes.
- The card has no error-correcting memory. A result that matters should be
  computed twice or checked against primecount.

## Wording that the evidence supports

"Revision f9a26ec131d33507 of gpu_sieve5.py passed the verification suite in this repository on
an RTX 3070 Ti, with documented supported input bounds (whole numbers up to 10^15). Its
predecessor, which a same-session comparison showed to be no faster, counted all primes below
10^13, returning 346,065,536,839, in a median of 11.24 seconds over 10 synchronized counting
calls in a warm process (14.04 s from process start to exit)."

Not supported: "independently verified", "formally proven", "world's fastest".

## Where things are

| | |
|---|---|
| Program under test | `gpu_sieve5.py` (repository root) |
| Technical report | `paper/gpu_sieve5_report.tex` |
| Test and benchmark scripts | `research/verify/tools`, `research/verify/benchmarks` |
| Summary of all tests | `research/verify/results/TEST_SUMMARY.md`, `test_summary.json` |
| One row per comparison | `research/verify/results/raw_results.csv.xz` (342,503 rows, all revisions; 52 MB when unpacked) |
| Sanitizer logs | `research/verify/sanitizer_logs` |
| CUDASieve build, notes and probes | `research/verify/cudasieve`, `research/verify/results/cudasieve_*`, `layer_probe*` |
| Documents | `research/verify/docs` (correctness argument, supported range, reproduction guide) |
| What changed since the previous revision | `CHANGELOG.md`, `research/verify/results/cleanup_notes.md` |
