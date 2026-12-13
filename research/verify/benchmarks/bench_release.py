"""T12: timing of the frozen release, three clocks kept apart.

Usage: python bench_release.py <N> <runs> [modes]      modes: any of cold,warm,event (default all three)

  cold   A fresh process per run through the unmodified command line.
         "end_to_end" = wall clock from starting the process to its exit: Python start, importing
         PyTorch, compiling the kernels, the program's built-in 10^7 warm-up and the count.
         "printed" = the time the program prints: its one counting call (host set-up, allocation,
         all launches, final synchronise), after its own small warm-up.
  warm   One process; warm-up counts first, then `runs` counting calls timed with the wall clock
         around count_primes (which ends with a full GPU synchronise).
  event  One process; every kernel launch is followed by a CUDA event, and the reported time is
         the sum of the GPU-side intervals between events: kernel execution only, no host work.
         The events themselves cost a little, so this mode is not mixed with the warm one.

Every run's count is compared with the known value. One CSV row per run in
results/benchmark_runs.csv; the statistics are computed from that file by bench_summary.py.
Run this with nothing else using the GPU.
"""
import csv
import ctypes
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import vlib  # noqa: E402

KNOWN = {10**9: 50847534, 10**10: 455052511, 10**11: 4118054813, 10**12: 37607912018,
         10**13: 346065536839, 10**14: 3204941750802}
OUT = os.path.join(vlib.RESULTS, "benchmark_runs.csv")
FIELDS = ["revision", "mode", "clock", "N", "run_index", "seconds", "count", "correct", "gpu_clock_mhz", "mem_clock_mhz",
          "temp_c", "power_w", "util_pct", "started"]


def smi():
    q = "clocks.gr,clocks.mem,temperature.gpu,power.draw,utilization.gpu"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(", ")
    return out if len(out) == 5 else [""] * 5


def main():
    n, runs = int(sys.argv[1]), int(sys.argv[2])
    modes = sys.argv[3].split(",") if len(sys.argv) > 3 else ["cold", "warm", "event"]
    want, rev = KNOWN[n], vlib.revision()
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()

    def row(mode, clock, i, secs, count):
        clk, mclk, temp, power, util = smi()
        w.writerow(dict(revision=rev, mode=mode, clock=clock, N=str(n), run_index=i, seconds=f"{secs:.4f}", count=str(count),
                        correct=int(count == want), gpu_clock_mhz=clk, mem_clock_mhz=mclk, temp_c=temp, power_w=power, util_pct=util,
                        started=time.strftime("%Y-%m-%d %H:%M:%S")))
        f.flush()
        print(f"{mode:5s} {clock:10s} N={n} run {i}: {secs:.4f} s  count {'ok' if count == want else 'WRONG ' + str(count)}", flush=True)

    if "cold" in modes:
        for i in range(runs):
            t = time.perf_counter()
            r = subprocess.run([sys.executable, vlib.SIEVE, str(n)], capture_output=True, text=True)
            wall = time.perf_counter() - t
            m = re.search(r"primes=(\d+) time=([0-9.]+)s", r.stdout)
            count = int(m.group(1)) if m and r.returncode == 0 else -1
            row("cold", "end_to_end", i, wall, count)
            row("cold", "printed", i, float(m.group(2)) if m else -1.0, count)

    if "warm" in modes or "event" in modes:
        import torch
        mod = vlib.load_sieve()
        gpu = mod.Gpu()
        # Warm-up: three counts (at N itself up to 10^13; 10^12 for larger N, where one count takes minutes).
        for _ in range(3):
            assert mod.count_primes(gpu, min(n, 10**13) if n <= 10**13 else 10**12) > 0

    if "warm" in modes:
        for i in range(runs):
            torch.cuda.synchronize()
            t = time.perf_counter()
            count = mod.count_primes(gpu, n)
            row("warm", "wall", i, time.perf_counter() - t, count)

    if "event" in modes:
        cuda, plain = gpu.cuda, mod.Gpu.launch
        pool, used = [], [0]

        def mark():
            if used[0] == len(pool):
                e = ctypes.c_void_p()
                assert cuda.cuEventCreate(ctypes.byref(e), 0) == 0
                pool.append(e)
            assert cuda.cuEventRecord(pool[used[0]], None) == 0
            used[0] += 1

        def timed(self, func, blocks, threads, params, shmem=0):
            if not used[0]:
                mark()
            plain(self, func, blocks, threads, params, shmem)
            mark()

        for i in range(runs):
            used[0] = 0
            mod.Gpu.launch = timed
            torch.cuda.synchronize()
            t = time.perf_counter()
            count = mod.count_primes(gpu, n)
            wall = time.perf_counter() - t
            mod.Gpu.launch = plain
            ms, total = ctypes.c_float(), 0.0
            for k in range(1, used[0]):
                assert cuda.cuEventElapsedTime(ctypes.byref(ms), pool[k - 1], pool[k]) == 0
                total += ms.value
            row("event", "gpu_events", i, total / 1000, count)
            row("event", "wall_with_events", i, wall, count)
    f.close()


main()
