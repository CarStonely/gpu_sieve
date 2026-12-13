# Timing of release 76067142da67bc0b

140 timed runs, 0 with a wrong count.

| N | mode | clock | runs | median s | min s | max s | Q1 s | Q3 s | IQR s | GPU temp C | GPU clock MHz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10^12 | cold | end_to_end | 15 | 3.696 | 3.674 | 3.828 | 3.689 | 3.709 | 0.020 | 51-59 | 2040-2055 |
| 10^12 | cold | printed | 15 | 0.865 | 0.859 | 0.882 | 0.862 | 0.869 | 0.007 | 51-59 | 2040-2055 |
| 10^12 | event | gpu_events | 15 | 0.828 | 0.828 | 0.828 | 0.828 | 0.828 | 0.000 | 59-60 | 2040-2040 |
| 10^12 | event | wall_with_events | 15 | 0.856 | 0.856 | 0.859 | 0.856 | 0.856 | 0.000 | 57-60 | 2040-2040 |
| 10^12 | warm | wall | 15 | 0.848 | 0.847 | 0.852 | 0.848 | 0.849 | 0.001 | 56-59 | 2040-2040 |
| 10^13 | cold | end_to_end | 10 | 14.040 | 14.022 | 14.048 | 14.039 | 14.045 | 0.006 | 56-63 | 2040-2040 |
| 10^13 | cold | printed | 10 | 11.206 | 11.195 | 11.211 | 11.200 | 11.209 | 0.009 | 56-63 | 2040-2040 |
| 10^13 | event | gpu_events | 10 | 11.256 | 11.253 | 11.282 | 11.254 | 11.259 | 0.005 | 66-66 | 2025-2025 |
| 10^13 | event | wall_with_events | 10 | 11.294 | 11.291 | 11.320 | 11.292 | 11.297 | 0.005 | 62-66 | 2025-2025 |
| 10^13 | warm | wall | 10 | 11.242 | 11.241 | 11.246 | 11.242 | 11.243 | 0.001 | 64-66 | 2025-2025 |
| 10^14 | cold | end_to_end | 3 | 154.826 | 154.693 | 154.845 | 154.759 | 154.835 | 0.076 | 61-66 | 2025-2025 |
| 10^14 | cold | printed | 3 | 151.957 | 151.808 | 152.000 | 151.882 | 151.978 | 0.096 | 61-66 | 2025-2025 |
| 10^14 | event | gpu_events | 3 | 152.309 | 152.290 | 152.311 | 152.299 | 152.310 | 0.011 | 63-67 | 2025-2025 |
| 10^14 | event | wall_with_events | 3 | 152.378 | 152.359 | 152.381 | 152.368 | 152.379 | 0.011 | 63-67 | 2025-2025 |
| 10^14 | warm | wall | 3 | 151.764 | 151.761 | 151.936 | 151.763 | 151.850 | 0.087 | 66-67 | 2025-2025 |

## What each clock includes

- cold / end_to_end: wall clock from starting `python gpu_sieve5.py N` to its exit. Python start-up, importing PyTorch, compiling the kernels with NVRTC (only option: `--gpu-architecture=sm_XY`), the built-in 10^7 warm-up count, the count itself.
- cold / printed: the time the program prints for its one counting call in that fresh process.
- warm / wall: wall clock around `count_primes` in a process that has already done three warm-up counts. Ends with a full GPU synchronise.
- event / gpu_events: sum of the GPU-side intervals between CUDA events recorded after every kernel launch (all five kernels of every batch). No host work. event / wall_with_events is the wall clock of those same runs.
- Every counting call regenerates the base primes (a CPU sieve up to sqrt(N)), rebuilds the pattern and work-item tables, allocates its GPU buffers and uploads them; all of that is inside the cold and warm clocks and outside the GPU-event clock.
- Reused between warm runs: the compiled kernels and PyTorch's pool of freed GPU memory. Nothing that depends on N is cached.
- No run was removed. Every run's count was compared with the published value.

## Every sample, in run order

- 10^12 cold end_to_end: 3.828, 3.706, 3.731, 3.717, 3.706, 3.712, 3.688, 3.690, 3.696, 3.687, 3.686, 3.674, 3.707, 3.692, 3.696
- 10^12 cold printed: 0.876, 0.874, 0.871, 0.867, 0.882, 0.862, 0.860, 0.866, 0.865, 0.865, 0.862, 0.862, 0.863, 0.863, 0.859
- 10^12 event gpu_events: 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828, 0.828
- 10^12 event wall_with_events: 0.857, 0.856, 0.856, 0.856, 0.856, 0.856, 0.856, 0.856, 0.856, 0.859, 0.856, 0.856, 0.856, 0.856, 0.856
- 10^12 warm wall: 0.847, 0.850, 0.847, 0.848, 0.847, 0.849, 0.848, 0.849, 0.848, 0.848, 0.848, 0.848, 0.849, 0.852, 0.852
- 10^13 cold end_to_end: 14.048, 14.048, 14.022, 14.040, 14.040, 14.039, 14.039, 14.046, 14.043, 14.026
- 10^13 cold printed: 11.205, 11.211, 11.209, 11.209, 11.197, 11.200, 11.206, 11.208, 11.195, 11.200
- 10^13 event gpu_events: 11.282, 11.253, 11.253, 11.260, 11.257, 11.254, 11.256, 11.260, 11.254, 11.255
- 10^13 event wall_with_events: 11.320, 11.291, 11.291, 11.297, 11.296, 11.292, 11.294, 11.298, 11.293, 11.293
- 10^13 warm wall: 11.241, 11.244, 11.242, 11.242, 11.242, 11.242, 11.242, 11.242, 11.246, 11.243
- 10^14 cold end_to_end: 154.693, 154.845, 154.826
- 10^14 cold printed: 151.808, 152.000, 151.957
- 10^14 event gpu_events: 152.311, 152.290, 152.309
- 10^14 event wall_with_events: 152.381, 152.359, 152.378
- 10^14 warm wall: 151.936, 151.764, 151.761
