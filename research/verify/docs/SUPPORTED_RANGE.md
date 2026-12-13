# Supported range of gpu_sieve5.py

Applies to the frozen release named in `results/test_summary.json`.

## What the program computes

`count_primes(gpu, N)` and `python gpu_sieve5.py N` return the number of primes p with p < N.
N itself is not counted: N = 3 gives 1 (the prime 2), N = 2 gives 0.

## Accepted input

| Input | Behaviour |
|---|---|
| Whole number 0 <= N <= 10^15, as digits (`1000000`) or exact scientific notation (`1e6`, `2.5e3`) | Counted. The text is converted exactly; no floating point is involved. |
| N > 10^15 | Refused: `N must be at most 1000000000000000`, exit code 2. |
| Negative, fractional (`1.5`, `1e-1`), not a number, digit separators, hex, other scripts' digits | Refused, exit code 2. |
| `count_primes` called with a float, a string or None for N | `TypeError`. A float is refused and never rounded. |
| `count_primes` or `Gpu` called with a setting that is not an integer (a float, NaN, infinity, a string) | `TypeError`. NumPy integers and other integer types are accepted. |
| `count_primes` with a negative N or N > 10^15 | `ValueError`. |

10^15 is the limit up to which the program was tested. The arithmetic limit is higher. With the default settings the 32-bit offsets
would hold up to about 3.4 * 10^15 (bucket offsets: batch span 3,012,034,560 + 22p < 2^32 gives
p < 58,315,124), but nothing above 10^15 has been run, so nothing above it is accepted.
Before this release the bound was parsed as a float; that was exact for every whole number up to
2^53 (about 9 * 10^15), so no earlier result inside the supported range was affected.

## Accepted configuration

| Setting | Accepted | Otherwise |
|---|---|---|
| `--threads` (threads per chunk) | multiples of 32 from 32 to 1024 | `SettingsError` |
| `--seg-words` (32-bit words per chunk) | 1 up to what one block's shared memory holds. On the RTX 3070 Ti the largest accepted value is 25,332 (101,328 bytes); 25,333 is refused. Independently of the GPU, more than 8,947,848 words is refused because a chunk must span fewer than 2^30 numbers. | `SettingsError` |
| `--batch` | any integer; used as min(max(batch, 1), 1024, number of chunks), and halved while the bucket buffer would exceed 2 GiB | clamped |
| `--groups` | any integer; used as min(max(groups, 1), 8) | clamped |
| `--large` (cut-off between medium and bucket primes) | any integer, subject to the two field limits below | `SettingsError` if a field would overflow |
| `--t1`, `--t2`, `--walk` (work-item thresholds) | any integer; they only choose which code path handles a prime | - |
| `bucket_threads` (function argument only) | multiples of 32 from 32 to 1024 | `SettingsError` |

A `SettingsError` is a `ValueError`. On the command line it is printed as one line
(`gpu_sieve5.py: error: ...`) with exit code 1. A refused setting never produces a count.

Every accepted setting returns the same count; settings only change the speed. Test T06 checks
this for 15 chunk shapes (down to a chunk of a single word) times 22 settings.

## Integer fields and their guards

| Quantity | Held in | Largest value needed at N = 10^15 | Guard |
|---|---|---|---|
| N, chunk start, batch start, a prime's multiple p * m | 64 bits | below 1.01 * 10^15 (2^64 is 1.8 * 10^19) | N <= 10^15 |
| Global bit index and its end `g_end` | 64 bits | 2.67 * 10^14 | N <= 10^15 |
| Total count | 64 bits | 2.98 * 10^13 | - |
| Sieving primes (all primes up to isqrt(N) = 31,622,776; there are 1,951,957) | 32 bits | 31,622,776 | N <= 10^15 |
| p^2 for a prime slot, including the unused-slot marker 2^32 - 1 | 64 bits | (2^32 - 1)^2 < 2^64 | - |
| Offset of a multiple inside a batch (bucket kernels) | 32 bits | batch span + 22p; at most 3,112,796,160 + 695,701,072 = 3,808,497,232 on this GPU | `batch_span + 22 * p_max < 2^32`, else SettingsError |
| (batch start mod p) + chunk offset (medium primes) | 32 bits | batch span + p | `batch_span + p_max < 2^32`, else SettingsError |
| 4 * (d0 + 29p) when turning a medium prime's first multiple into a bit index | 32 bits | 4 * 30 * p; needs p < 35,791,394 | `4 * (max(SPAN, p) + 29p) < 2^32`, else SettingsError |
| Bucket multiplier m (next multiple is p * m) | 43 bits | (N + batch span) / (smallest bucket prime); with the default cut-off 1.46 * 10^9 | `(N + batch_span) // p_min + 64 < 2^43`, else SettingsError. At N = 10^15 this refuses bucket primes below 127. |
| Distance dm to the next multiplier coprime to 7, 11, 13 | 5 bits | 18 | exhaustive check (component test C5) |
| Position in the wheel of 30030 | 16 bits | 5,759 | - |
| Index of a prime slot in a work item | 18 bits | 262,144 slots. Default settings use 55,519 medium primes. | more slots: SettingsError ("use a smaller --large"). Reached when `--large` is above about 3.68 million and N is large enough to have that many primes. |
| Trip count of a walk item | 10 bits | values of 1,024 or more are stored as 0 and recomputed in the kernel | - |
| Bucket entry (bit position in a chunk) | 32 bits | below 32 * seg_words | - |
| 4 * (offset of a hit in its chunk), in `bucket_scatter` | 32 bits | below 4 * span = 480 * seg_words | `120 * seg_words < 2^30`, else SettingsError (when the `Gpu` is created) |
| Number of bucket entries in a batch | 32 bits | the buffer is at most 2 GiB (2^29 entries) unless the batch is already a single chunk | batch is halved to fit |
| Reciprocal floor(2^32 / p) | 32 bits | valid for 2 <= p <= 2^31 | all divisors are primes >= 7 or pattern periods < 2^31 |

Within N <= 10^15 and the chunk sizes this GPU accepts, the first three 32-bit guards cannot
fire (the table shows the worst case stays below 2^32). They are there so that a larger chunk on
a GPU with more shared memory, or a future higher limit, is refused instead of wrapping around.
The multiplier guard and the slot guard can fire with unusual `--large` values and are tested
(T09, part H).

The guards were asserts before this release. Two were weaker than the code needs:
`n // p_min < 2^43` ignored that the stored multiplier runs a little past N (it could only be
violated with `--large` below about 114 and N within about 900 of 113 * 2^43), and
`29 * p < 2^32` did not cover the factor 4 in the bit-index formula (unreachable below 10^15,
where primes stay under 31.7 million). No wrong count was ever produced through either; both are
now exact.

## Not supported

- N above 10^15.
- Counting in an interval [a, b), listing primes, or anything other than the count below N.
- More than one GPU. Operating systems other than Windows (the program loads `nvcuda.dll` and
  PyTorch's `nvrtc64_120_0.dll` by name).
- GPUs whose blocks have less shared memory than the chosen chunk (the default chunk needs
  98,048 bytes). The program refuses these with a SettingsError, and a smaller `--seg-words` is needed.
- Running under `python -O` is supported, because no check depends on `assert`.

## Time and memory to expect (RTX 3070 Ti, default settings)

Measured times are in `results/benchmark_summary.md`: about 0.85 s at 10^12, 11.2 s at 10^13 and
152 s at 10^14 for the counting call, plus about 2.8 s to start Python, import PyTorch and
compile the kernels. A full count at 10^15 was run once and returned the correct value; it was
not timed on an idle machine (expect roughly half an hour or more).

The host process uses about 650 MB of RAM, almost all of it PyTorch itself. On the GPU the
program frees its buffers after every count, but PyTorch keeps freed memory in a pool for reuse;
the program hands the pool back to the driver once it exceeds 3 GiB. In the 45-minute soak test
(11,050 counts in one process) the pool settled at 2.4 GB and the process's memory stayed flat
from then on (`results/soak.csv`).
