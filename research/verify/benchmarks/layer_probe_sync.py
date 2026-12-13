"""What does a tiny launch followed by a wait cost, natively on Windows and in the CUDASieve container?

Above 2^40 CUDASieve works in rounds of 2^24 numbers; each round is a few kernel launches with waits
(cudaDeviceSynchronize) in between, about 530,000 rounds for 0..10^13.  gpu_sieve5.py queues all its
launches and waits once at the end.  This probe measures the fixed cost of the launch-and-wait pattern
with a kernel that does almost nothing (one atomic add), using the same kernel source on both sides.

Usage: python layer_probe_sync.py <rounds>
Appends to results/layer_probe_sync.csv and prints microseconds per round.
"""
import csv
import ctypes
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import vlib  # noqa: E402

WORK = os.path.join(vlib.VERIFY, "cudasieve")
IMAGE = "cudasieve-bench:53433f4"
OUT = os.path.join(vlib.RESULTS, "layer_probe_sync.csv")
FIELDS = ["side", "pattern", "rounds", "seconds", "microseconds_per_round", "counter", "started"]


def windows_side(rounds):
    import torch
    src = open(os.path.join(WORK, "layer_probe_kernel.cu"), encoding="utf-8").read()
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    os.add_dll_directory(lib)
    nvrtc = ctypes.WinDLL(os.path.join(lib, "nvrtc64_120_0.dll"))
    major, minor = torch.cuda.get_device_capability()
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"probe.cu", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{major}{minor}".encode())
    assert nvrtc.nvrtcCompileProgram(prog, 1, opts) == 0
    size = ctypes.c_size_t()
    nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size))
    cubin = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    cuda = ctypes.WinDLL("nvcuda.dll")
    dev = torch.zeros(1, dtype=torch.int64, device="cuda")
    module, func = ctypes.c_void_p(), ctypes.c_void_p()
    assert cuda.cuModuleLoadData(ctypes.byref(module), cubin) == 0
    assert cuda.cuModuleGetFunction(ctypes.byref(func), module, b"probe_atomic") == 0
    arg = ctypes.c_void_p(dev.data_ptr())
    arr = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(arg), ctypes.c_void_p))

    def launch():
        cuda.cuLaunchKernel(func, 1, 1, 1, 256, 1, 1, 0, None, arr, None)

    wait = cuda.cuCtxSynchronize                    # the driver call behind cudaDeviceSynchronize
    out = []
    for pattern in ("single", "round"):
        for rep in range(-1, 3):                    # rep -1 is the warm-up
            dev.zero_()
            wait()
            t = time.perf_counter()
            if pattern == "single":
                for _ in range(rounds):
                    launch()
                    wait()
            else:
                for _ in range(rounds):
                    wait()
                    launch()
                    launch()
                    wait()
                    launch()
            wait()
            secs = time.perf_counter() - t
            if rep >= 0:
                out.append((pattern, secs, int(dev.item())))
    return out


def container_side(rounds):
    job = ("#!/bin/bash\ncd /tmp\n"
           "/opt/cuda/bin/nvcc -ccbin g++ -std=c++14 -arch=sm_86 -I /work /work/layer_probe_sync_main.cu -o /tmp/probe_sync "
           "> /tmp/build.log 2>&1 || { echo \"BUILDFAIL|$(tr '\\n|' '  ' < /tmp/build.log)\"; exit 3; }\n"
           f"/tmp/probe_sync {rounds}\n")
    with open(os.path.join(WORK, "_job.sh"), "w", encoding="utf-8", newline="\n") as f:
        f.write(job)
    r = subprocess.run(["docker", "run", "--rm", "--gpus", "all", "-v", f"{WORK}:/work:ro", IMAGE, "bash", "/work/_job.sh"],
                       capture_output=True, text=True)
    out = []
    for ln in r.stdout.splitlines():
        part = ln.split("|")
        if part[0] == "SYNC":
            out.append((part[1], float(part[3]), int(part[4])))
        else:
            print(ln)
    if r.returncode != 0:
        print("container exit", r.returncode, r.stderr[-300:])
    return out


def main():
    rounds = int(sys.argv[1])
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    print("GPU before:", vlib.gpu_state())
    for side, fn in (("windows", windows_side), ("container", container_side)):
        rows = fn(rounds)
        for pattern, secs, counter in rows:
            w.writerow(dict(side=side, pattern=pattern, rounds=rounds, seconds=f"{secs:.6f}", microseconds_per_round=f"{secs / rounds * 1e6:.2f}",
                            counter=counter, started=time.strftime("%Y-%m-%d %H:%M:%S")))
        f.flush()
        for pattern, per in (("single", 1), ("round", 3)):
            v = [r[1] for r in rows if r[0] == pattern]
            good = all(r[2] == rounds * per for r in rows if r[0] == pattern)
            if v:
                m = statistics.median(v)
                print(f"{side:9s} {pattern:6s}: median {m / rounds * 1e6:8.2f} microseconds per round "
                      f"(min {min(v) / rounds * 1e6:.2f}, max {max(v) / rounds * 1e6:.2f}, {len(v)} x {rounds} rounds, counter {'correct' if good else 'WRONG'})")


if __name__ == "__main__":
    main()
