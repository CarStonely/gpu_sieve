# Reproducing the results

Everything in `results/` was produced by the scripts in `tools/` and `benchmarks/` on one PC.
This file says how to repeat it on another one. Nothing here has been repeated by a second
person yet. Until someone does, the timings should be described as measured by the author on one
machine and should not be called independently verified.

## 1. What you need

| Item | Version used | Notes |
|---|---|---|
| GPU | NVIDIA GeForce RTX 3070 Ti, 8 GB, driver 577.00 | Any NVIDIA GPU whose blocks have at least 98,048 bytes of shared memory runs the default chunk; smaller ones need `--seg-words`. Times will differ. |
| OS | Windows 10 (the program loads `nvcuda.dll` and PyTorch's `nvrtc64_120_0.dll` by name) | |
| Python | 3.14.0 | |
| PyTorch | 2.11.0+cu128 (CUDA 12.8 runtime, includes the NVRTC compiler) | No CUDA toolkit is needed. |
| NumPy, SymPy | 2.4.2, 1.14.0 | SymPy is used by the tests only. |
| primecount | 9.1, Windows x64 build from the project's GitHub releases | Reference for counts. SHA-256 of `primecount-9.1-win-x64.zip`: `bb9b23bc3520fcc7ecbb63f16f4b23f33d2672aae776206ab3993c1b17c96cfd` |
| primesieve | 12.18, Windows x64 build from the project's GitHub releases | Second reference and CPU comparison. SHA-256 of `primesieve-12.18-win-x64.zip`: `d8734b1aa766b4c64752deb5d47d915dbdcda859b92a5e28417261c8ed2f4f25` |
| compute-sanitizer (only for T07) | 2025.1.0 from NVIDIA's `cuda_sanitizer_api-windows-x86_64-12.8.93-archive.zip` | SHA-256 `0b0dd24ebdf0ab1c6508df609723629e24821e882267823a6fa5753791fd9230` |

Folder layout the scripts expect (the third-party programs are not part of this package):

```
<root>/gpu_sieve5.py                         the program under test
<root>/primecount_dl/primecount.exe
<root>/primesieve_dl/primesieve.exe
<root>/sanitizer_dl/cuda_sanitizer_api-windows-x86_64-12.8.93-archive/compute-sanitizer/compute-sanitizer.exe
<root>/research/verify/tools, benchmarks, docs, results, sanitizer_logs
<root>/research/phase3/tools/cubin_cmp.py    compares the compiled kernels of two source files
```

## 2. Check that you have the same program

```
python -c "import hashlib;print(hashlib.sha256(open('gpu_sieve5.py','rb').read()).hexdigest())"
```

must print the SHA-256 given at the top of `docs/CORRECTNESS_PROOF.md` (the first 16 hex digits
are the "revision" in every result row). The file must be byte-identical, including line endings.

## 3. One count

```
python gpu_sieve5.py 1e13
```

prints one line with `primes=346065536839` and the time of the counting call. Known values:
10^12: 37,607,912,018; 10^13: 346,065,536,839; 10^14: 3,204,941,750,802; 10^15: 29,844,570,422,669.

## 4. The correctness tests

Run from `research/verify`. Each script appends one row per comparison to
`results/raw_results.csv` (revision, test, configuration, seed, N, expected, actual, pass,
reference, time) and one summary line to `results/<test>.txt`, and exits non-zero on any mismatch.
The rows of the runs reported here are distributed compressed, as `results/raw_results.csv.xz`
(52 MB when unpacked; `results/raw_results_archive.txt` gives its checksum and how to unpack it).
A test that is run again creates `results/raw_results.csv` next to the archive, and
`tools/make_summary.py` reads both files.

```
sh tools/run_release_suite.sh              T04, T08, T09, T17, negative controls, T05, T05b, T03, T06, T02, T01,
                                           T10 and T16 (small, full, control) in a row; 71 minutes on the reference PC
sh tools/run_long_tests.sh                 T07 (needs compute-sanitizer; see section 6), T11 (45-minute soak),
                                           T16 against the published counts at 10^15, and one plain run of
                                           `python gpu_sieve5.py 1e15`; about two and a half hours
python tools/make_summary.py               collects everything into results/test_summary.json and TEST_SUMMARY.md
```

Both runner scripts run every test even if an earlier one failed, print the exit code of each, and
end with a count of the failures. Their own exit status is 0 only if every test passed (for the long
tests, also only if the plain run printed the published count for 10^15), so they can be used in
automation. `sh tools/test_runner_scripts.sh tools` checks this behaviour with stand-in tests in a
few seconds.

Single tests: `python tools/test_known_counts.py` (T01), `test_small_prefixes.py` (T02),
`test_randomized_counts.py [seed]` (T03, default seed 20261207), `test_boundaries.py` (T04),
`test_bitmap_oracle.py [exhaustive] [paths] [large]` (T05), `test_window.py [validate] [high]`
(T05 above 10^14), `test_config_invariance.py` (T06), `run_sanitizer.py [calibrate] [all]` (T07),
`test_components.py [C1 .. C7]` (T08), `test_integer_bounds.py` (T09),
`test_determinism.py [a] [b] [c] [d]` (T10), `run_soak.py [minutes]` (T11),
`test_residue_classes.py [small] [full] [control] [published15]` (T16),
`test_lifecycle.py [cycles]` (T17, default 150), `test_negative_controls.py`.

T16 counts the survivors of each of the 32 residue classes modulo 120 separately and compares
every class with an independent CPU sieve; `published15` runs to 10^15 and compares the totals of
the classes 4k+1 and 4k+3 with OEIS A091098 and A091099. T17 creates and closes the compiled
kernels repeatedly, including through error paths, and requires process and GPU memory to stay
flat; `benchmarks/leak_probe.py <program.py>` is the same measurement for any copy of the program
(`results/lifecycle_probe.txt` shows it on the previous revision, which did leak).

The random tests are seeded, so a repeat compares the same bounds. The long parts of the suite
are T02 (50,000 tiny counts), T03, T05, T06 and T16.

The references are independent of the GPU code. They are a plain bytearray sieve and trial division for
small bounds, primecount (combinatorial) and primesieve (CPU sieve) for large ones, and for the
bitmap oracle a segmented NumPy sieve written for the tests. None of them imports the program.

## 5. Timing

Close everything else that uses the GPU (browsers and video players included) and run, from
`research/verify`:

```
python benchmarks/bench_release.py 1000000000000 15
python benchmarks/bench_release.py 10000000000000 10
python benchmarks/bench_release.py 100000000000000 3
python benchmarks/bench_competitors.py run 1000000000000 5 10
python benchmarks/bench_competitors.py run 10000000000000 3 10
python benchmarks/bench_summary.py
python benchmarks/bench_competitors.py report
```

Three clocks are reported separately and must not be mixed up when quoting a number:

- *End to end* is the time from starting `python gpu_sieve5.py N` to its exit. It includes starting Python,
  importing PyTorch, compiling the kernels and a small built-in warm-up.
- The *counting call* is the time the program prints (or the wall clock around `count_primes` in an
  already warm process). This is the figure the "under 12 seconds at 10^13" statement refers to.
- *GPU kernels only* is the sum of the intervals between CUDA events placed after every launch.

`results/benchmark_runs.csv` has every sample with GPU temperature, clock and power at the end
of the run; `results/benchmark_summary.md` has median, minimum, maximum and inter-quartile range;
`results/hardware.json` has the machine description.

When reporting a reproduction, please give: GPU model and driver, PyTorch version, the three
medians with their ranges, the number of runs, and whether every count matched.

### 5b. CUDASieve on the same card (optional)

CUDASieve is a Linux program, so it is built and run in a Linux container. This needs Docker
Desktop with the WSL2 back end and GPU support (`docker run --gpus all ... nvidia-smi` must show
the card). None of the downloads are part of this package.

| Item | Source | Size, SHA-256 |
|---|---|---|
| `nvidia/cuda:12.8.1-base-ubuntu22.04` | Docker Hub; pinned in the Dockerfile as `nvidia/cuda@sha256:001469ea0f3dec85a1ca929aeea3b58ae369d4c11228b10aec1f642bb6ca7a6f` | 98.5 MB |
| `cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz` | NVIDIA CUDA 12.8.1 redistributables | 79,015,464 bytes, `9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3` |
| `cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz` | same | 1,354,240 bytes, `8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68` |
| `cuda_profiler_api-linux-x86_64-12.8.90-archive.tar.xz` | same | 16,180 bytes, `f97b3779e909caa5edf56606432ec1dd3173a5d3d503ef39f367467dbdb006b7` |
| CUDASieve source, commit `53433f46b759b5c5cc31f7979ac510203354d489` | `github.com/curtisseizert/CUDASieve`, archive of that commit | 216,760 bytes, `81736772db49303c18e294ca6902c6187787e913b43cf4fce7a60efc6b4eb274` (GitHub does not publish a hash; this is what was received) |
| Ubuntu packages `g++`, `make`, `unzip`, `xz-utils` | Ubuntu 22.04 archive, installed while building the image | 67.6 MB |

```
python tools/fetch_cudasieve_inputs.py <root>/cudasieve_dl
docker build -t cudasieve-bench:53433f4 -f cudasieve/Dockerfile <root>/cudasieve_dl
python benchmarks/bench_cudasieve.py verify
python benchmarks/layer_probe.py 15 2 8192 3
python benchmarks/layer_probe_atomic.py 5 100000
bash tools/run_cudasieve_timing.sh
python benchmarks/bench_competitors.py report
```

CUDASieve's source is not edited. The build differs from a plain `make` in two ways, both in the
Dockerfile. The GPU type is set to `sm_86` (the makefile's header says to do this), and
`make obj/` is run first because the makefile compiles `obj/main.o` before creating `obj/`.
CUDASieve is run with `-s`; without it the program did not terminate in this container
(`cudasieve/COMPARISON_NOTES.md`).

## 6. Sanitizer (T07)

On Windows, compute-sanitizer needs the registry value
`HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger\EnableInterface` (DWORD) set to 1 and its own
folder on PATH (the script adds it for the child process). The workloads are small on purpose:
the sanitizer slows kernels down by a large factor and Windows resets a GPU whose single launch
runs longer than about two seconds. Logs go to `sanitizer_logs/<tool>_<workload>.log`.

Windows cannot start a program whose full path is longer than 260 characters. If the project
sits in a deep folder, copy the `compute-sanitizer` folder to a short path and set the
environment variable `SANITIZER_DIR` to it before running `tools/run_sanitizer.py` (this was
necessary on the reference machine).

## 7. What a mismatch would look like

Any wrong count prints a line starting with `MISMATCH`, is written to the raw file with
`pass = 0`, and makes the script exit with code 1. `tools/test_negative_controls.py` shows that
the tests can fail. It runs eight deliberately broken variants and requires each to be caught.
