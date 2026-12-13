# Changelog

A release is identified by the first 16 hexadecimal digits of the SHA-256 of `gpu_sieve5.py`.

## Unreleased

Test tooling only; `gpu_sieve5.py` is unchanged (revision f9a26ec131d33507).

- `tools/run_release_suite.sh` and `tools/run_long_tests.sh` now exit with status 1 if any test
  failed. Before, they printed each test's exit code but always ended with status 0. The results
  published for 1.0.0 were not affected, because the test summary is built from each test's own
  result line.
- `tools/run_long_tests.sh` also checks that the plain run at 10^15 prints the published count.
- Added `tools/test_runner_scripts.sh`, which checks the exit status of both runners with
  stand-in tests.

## 1.0.0 (revision f9a26ec131d33507)

First public release.

- Counts the primes below N for any whole number 0 <= N <= 10^15 on one NVIDIA GPU.
- Tested against independent programs, bit for bit against a CPU sieve, per residue class, and
  under NVIDIA's compute-sanitizer; see `research/verify/VERIFICATION_REPORT.md`.
- Written correctness argument, checked a second time against the code; see
  `research/verify/docs/CORRECTNESS_PROOF.md` and `research/verify/results/proof_review.md`.
- Windows only.

### Changes since the unpublished revision 76067142da67bc0b

That revision passed the full test suite on 7 December 2026 but was not released. Details and
evidence: `research/verify/results/cleanup_notes.md`.

Fixed:

- A setting that is not an integer (for example `large=float("nan")` through the Python
  interface) could give a wrong count without an error. Settings are now checked to be integers.
  The command line was never affected.
- Creating many `Gpu` objects in one process leaked memory, because compiler programs and CUDA
  modules were never released. They are now released; `Gpu` has `close()` and works as a context
  manager.
- An unsynchronised (and unused) read in the `bucket_scatter` kernel was removed.
- A chunk too large for the kernels' 32-bit offsets is refused by an explicit check instead of
  relying on the GPU to refuse the memory.

Changed:

- The source was reorganised for readability: shorter functions on the host, the sieve kernel
  split into named functions, descriptive names, no line over 100 characters. A paired timing
  comparison showed no change in speed.
- The header comment no longer carries measured timings.

Added:

- Test T16: primes per residue class modulo 120 against an independent CPU sieve, and modulo 4
  against published counts.
- Test T17: repeated creation and release of the compiled kernels.
- A technical report (`paper/`).
