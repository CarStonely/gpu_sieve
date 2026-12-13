"""Statistics for T12 from results/benchmark_runs.csv, and the hardware record.

Usage: python bench_summary.py            writes results/benchmark_summary.md and results/hardware.json
Median, minimum, maximum, quartiles and inter-quartile range per (N, mode, clock), plus every sample.
Only rows of the current release revision are used; a wrong count in any row is reported loudly.
"""
import csv
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import vlib  # noqa: E402


def ps(cmd):
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def hardware():
    import torch
    q = "name,memory.total,driver_version,vbios_version,temperature.gpu,clocks.gr,clocks.mem,clocks.max.gr,power.draw,power.limit,pstate"
    smi = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    os.add_dll_directory(lib)
    nvrtc = ctypes.WinDLL(os.path.join(lib, "nvrtc64_120_0.dll"))
    a, b = ctypes.c_int(), ctypes.c_int()
    nvrtc.nvrtcVersion(ctypes.byref(a), ctypes.byref(b))
    return {
        "gpu (nvidia-smi: " + q + ")": smi,
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability())),
        "cpu": ps("(Get-CimInstance Win32_Processor).Name"),
        "ram_gb": ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "nvrtc": f"{a.value}.{b.value}",
        "numpy": __import__("numpy").__version__,
        "program": "gpu_sieve5.py",
        "program_sha256": __import__("hashlib").sha256(open(vlib.SIEVE, "rb").read()).hexdigest(),
        "commands": {
            "cold": "python gpu_sieve5.py <N>   (fresh process per run, timed from outside and by the program)",
            "warm and event": "python research/verify/benchmarks/bench_release.py <N> <runs> warm,event",
        },
    }


def main():
    rev = vlib.revision()
    rows = [r for r in csv.DictReader(open(os.path.join(vlib.RESULTS, "benchmark_runs.csv"), encoding="utf-8")) if r["revision"] == rev]
    wrong = [r for r in rows if r["correct"] != "1"]
    groups = {}
    for r in rows:
        groups.setdefault((int(r["N"]), r["mode"], r["clock"]), []).append(r)
    out = [f"# Timing of release {rev}", "",
           f"{len(rows)} timed runs, {len(wrong)} with a wrong count.", "",
           "| N | mode | clock | runs | median s | min s | max s | Q1 s | Q3 s | IQR s | GPU temp C | GPU clock MHz |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for (n, mode, clock), g in sorted(groups.items()):
        v = sorted(float(r["seconds"]) for r in g)
        q = statistics.quantiles(v, n=4, method="inclusive") if len(v) > 1 else [v[0]] * 3
        temps = [int(r["temp_c"]) for r in g if r["temp_c"].strip().isdigit()]
        clks = [int(r["gpu_clock_mhz"]) for r in g if r["gpu_clock_mhz"].strip().isdigit()]
        e = len(str(n)) - 1
        name = f"10^{e}" if n == 10**e else str(n)
        out.append(f"| {name} | {mode} | {clock} | {len(v)} | {statistics.median(v):.3f} | {v[0]:.3f} | {v[-1]:.3f} | {q[0]:.3f} | {q[2]:.3f} | "
                   f"{q[2] - q[0]:.3f} | {min(temps) if temps else ''}-{max(temps) if temps else ''} | {min(clks) if clks else ''}-{max(clks) if clks else ''} |")
        detail.append(f"- {name} {mode} {clock}: " + ", ".join(f"{float(r['seconds']):.3f}" for r in g))
    out += ["", "## What each clock includes", "",
            "- cold / end_to_end: wall clock from starting `python gpu_sieve5.py N` to its exit. Python start-up, importing PyTorch, "
            "compiling the kernels with NVRTC (only option: `--gpu-architecture=sm_XY`), the built-in 10^7 warm-up count, the count itself.",
            "- cold / printed: the time the program prints for its one counting call in that fresh process.",
            "- warm / wall: wall clock around `count_primes` in a process that has already done three warm-up counts. "
            "Ends with a full GPU synchronise.",
            "- event / gpu_events: sum of the GPU-side intervals between CUDA events recorded after every kernel launch "
            "(all five kernels of every batch). No host work. event / wall_with_events is the wall clock of those same runs.",
            "- Every counting call regenerates the base primes (a CPU sieve up to sqrt(N)), rebuilds the pattern and work-item tables, "
            "allocates its GPU buffers and uploads them; all of that is inside the cold and warm clocks and outside the GPU-event clock.",
            "- Reused between warm runs: the compiled kernels and PyTorch's pool of freed GPU memory. Nothing that depends on N is cached.",
            "- No run was removed. Every run's count was compared with the published value.",
            "", "## Every sample, in run order", ""] + detail + [""]
    open(os.path.join(vlib.RESULTS, "benchmark_summary.md"), "w", encoding="utf-8").write("\n".join(out))
    json.dump(hardware(), open(os.path.join(vlib.RESULTS, "hardware.json"), "w", encoding="utf-8"), indent=2)
    print("\n".join(out))
    sys.exit(1 if wrong else 0)


main()
