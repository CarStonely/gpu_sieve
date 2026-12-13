# gpu_sieve5: counting primes on an NVIDIA GPU

`gpu_sieve5.py` counts the primes below N with a segmented sieve of Eratosthenes that runs on
the GPU. It is a single Python file. The CUDA kernels are stored in it as text and compiled at
start-up with the compiler that ships inside PyTorch, so a CUDA toolkit does not have to be
installed.

```
> python gpu_sieve5.py 1e9
GPUv5   N=1000000000 primes=50847534 time=0.016s  (chunk=95KB threads=1024 max batch=1024 groups=4 t1=0 t2=600 walk=20000, compile 0.76s)
```

The program prints the number of primes p with p < N, so N itself is never counted. It accepts
whole numbers from 0 to 10^15 and refuses anything else with a message. This is version 1.0.0.
It has been tested by the author on one PC, and the results have not yet been reproduced by
anyone else.

Only `gpu_sieve5.py` is needed to run the program. The rest of the repository is the technical
report and the material used to test the program.

## Running it

The program needs Windows, an NVIDIA GPU, Python and the packages in `requirements.txt`. With
the default settings the GPU has to provide 98,048 bytes of shared memory per block; a smaller
GPU needs a smaller `--seg-words`. Because `nvcuda.dll` and PyTorch's NVRTC library are loaded
by their Windows names, the program does not run on Linux in its present form.

```
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==2.4.2
python gpu_sieve5.py 1e12
python gpu_sieve5.py --help
```

It can also be called from Python:

```python
from gpu_sieve5 import Gpu, count_primes

with Gpu() as gpu:
    print(count_primes(gpu, 10**12))    # 37607912018
```

## Measured results

The figures below are medians in seconds on one PC (RTX 3070 Ti 8 GB, driver 577.00, i9-11900K,
Windows 10, Python 3.14, PyTorch 2.11.0+cu128). The count of every run was checked against the
published value.

| N | Counting call | From starting the process to its exit | Runs |
|---|---|---|---|
| 10^12 | 0.85 | 3.70 | 15 |
| 10^13 | 11.24 | 14.04 | 10 |
| 10^14 | 151.8 | 154.8 | 3 |

The two columns are different clocks. The counting call is the single synchronized call that
does the sieving in a process that is already running. The second column is the time you wait
after typing the command, which adds about 2.8 s for starting Python, importing PyTorch,
compiling the kernels and a short warm-up.

These figures were measured on the revision before this release and were not measured again. A
comparison of the two revisions in one session showed the release to be no slower.

A single run to 10^15 took 44.8 minutes and returned the published value. The GPU was not
checked to be idle during that run, so the figure is not a benchmark.

On the same PC, primesieve 12.18 with 16 threads took 17.8 s for 10^12 and 210 s for 10^13.
primecount 9.1 took 0.03 s for either. It computes the count with a combinatorial formula and
does not sieve, and it is the better tool if only the count is wanted.

## How it was checked

Revision `f9a26ec131d33507` (the first 16 hex digits of the file's SHA-256) passed every test
with zero mismatches. The tests were:

- published values of pi(10^k), every bound from 0 to 20,000, and 1,348 seeded random bounds up
  to 10^14, compared with a plain sieve, primecount and primesieve;
- 49,733 whole chunks (9.7 billion bits) compared bit for bit with a CPU sieve;
- counts per residue class modulo 120 compared with an independent CPU sieve, which detects
  errors that cancel in a total;
- 15 combinations of chunk size and thread count with 22 settings each, which all have to give
  the same answers;
- NVIDIA's compute-sanitizer (memcheck, racecheck, initcheck, synccheck), which reported nothing;
- repeated runs, a 45-minute soak test, and repeated creation and release of the kernels, during
  which memory use stayed flat;
- eight deliberately broken variants of the program, all of which the tests caught.

A written correctness argument maps each claim to source lines. It is informal and has not been
machine-checked, and nobody other than the author has reviewed it. A second line-by-line check
of the argument against the code found one defect, which is fixed in this release.

## Further reading

| | |
|---|---|
| [paper/gpu_sieve5_report.pdf](paper/gpu_sieve5_report.pdf) | Technical report (10 pages) on the design, the measurements, the verification and the limitations. The LaTeX source is next to it. |
| [VERIFICATION_REPORT.md](research/verify/VERIFICATION_REPORT.md) | Every test with its numbers, the defects found and fixed, and what has not been established. |
| [CORRECTNESS_PROOF.md](research/verify/docs/CORRECTNESS_PROOF.md) | The correctness argument. [proof_review.md](research/verify/results/proof_review.md) lists what the second check of it found. |
| [SUPPORTED_RANGE.md](research/verify/docs/SUPPORTED_RANGE.md) | Accepted input and settings. |
| [REPRODUCIBILITY.md](research/verify/docs/REPRODUCIBILITY.md) | Exact versions and the commands for every test and benchmark. |
| [CHANGELOG.md](CHANGELOG.md) | Changes in this release. |

## Limitations

Everything here was measured by one person on one machine and has not been verified
independently. The program has not been formally proven correct. It was tested on one GPU model
with one driver under Windows.

No claim is made that this is the fastest GPU sieve. Only one other GPU sieve (CUDASieve) was
run, and it ran in a Linux container on Windows, which is not its home platform. The details are
in [COMPARISON_NOTES.md](research/verify/cudasieve/COMPARISON_NOTES.md).

The GPU has no error-correcting memory. A result that matters should be computed twice or
compared with primecount.

If you run the program on your own hardware, a report of your GPU, driver, timings and whether
every count matched would be welcome.

## Repository contents

| Path | Contents |
|---|---|
| `gpu_sieve5.py` | The program, byte-identical to the tested release. |
| `paper/` | The technical report as PDF and LaTeX source. |
| `research/verify/VERIFICATION_REPORT.md` | Tests, defects found, and open points. |
| `research/verify/docs` | Correctness argument, supported range, reproduction guide. |
| `research/verify/tools`, `benchmarks` | Test and benchmark scripts. |
| `research/verify/results`, `sanitizer_logs` | Raw results and logs. `raw_results.csv.xz` has one row per comparison and is 52 MB when unpacked. |
| `research/verify/cudasieve` | Build file, notes and probes for the CUDASieve comparison. CUDASieve's code is not included. |
| `research/verify/gpu_sieve5_*.py`, `research/verify/work` | Earlier revisions of the program that the result files refer to. They are kept for the record and should not be used. |
| `MANIFEST.txt` | SHA-256 of every packaged file. |

In the logs, folder names of the original machine are replaced by `<root>`, `<scratch>` and
`<user>`, and the name of one unrelated desktop program in a list of GPU users by `<desktop app>`.
Files are stored without line-ending conversion (`.gitattributes`), so the hashes in
`MANIFEST.txt` remain valid after cloning.

## Licence

MIT, see [LICENSE](LICENSE). The third-party programs used for comparison (primecount, primesieve,
CUDASieve, NVIDIA's tools) are not included and have their own licences.
