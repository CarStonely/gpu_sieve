"""Does the Docker/WSL2 layer slow a compute-bound kernel down?

The same kernel source (cudasieve/layer_probe_kernel.cu) is run two ways on the same GPU:
  windows    compiled with NVRTC 12.8 (the compiler gpu_sieve5.py uses) and launched natively;
  container  compiled with nvcc 12.8 in the CUDASieve container and launched through Docker's WSL2 layer.
Each side does one untimed warm-up launch, then <launches> launches, each followed by a full
synchronise and timed with the wall clock.  Both must return the same sum.

Usage: python layer_probe.py <launches> <rounds> <blocks> [repeats]
Appends to results/layer_probe.csv and prints a summary.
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
OUT = os.path.join(vlib.RESULTS, "layer_probe.csv")
FIELDS = ["side", "repeat", "launch", "seconds", "launches", "rounds", "blocks", "sum", "started"]


def windows_side(launches, rounds, blocks):
    import torch
    src = open(os.path.join(WORK, "layer_probe_kernel.cu"), encoding="utf-8").read()
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    os.add_dll_directory(lib)
    nvrtc = ctypes.WinDLL(os.path.join(lib, "nvrtc64_120_0.dll"))
    major, minor = torch.cuda.get_device_capability()
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"probe.cu", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{major}{minor}".encode())
    if nvrtc.nvrtcCompileProgram(prog, 1, opts) != 0:
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.value.decode())
    size = ctypes.c_size_t()
    nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size))
    cubin = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    cuda = ctypes.WinDLL("nvcuda.dll")
    total = torch.zeros(1, dtype=torch.int64, device="cuda")
    module, func = ctypes.c_void_p(), ctypes.c_void_p()
    assert cuda.cuModuleLoadData(ctypes.byref(module), cubin) == 0
    assert cuda.cuModuleGetFunction(ctypes.byref(func), module, b"probe") == 0

    def launch(seed, r):
        args = [ctypes.c_void_p(total.data_ptr()), ctypes.c_uint(seed), ctypes.c_uint(r)]
        arr = (ctypes.c_void_p * 3)(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        code = cuda.cuLaunchKernel(func, blocks, 1, 1, 256, 1, 1, 16384, None, arr, None)
        assert code == 0, code
        torch.cuda.synchronize()

    launch(0, 1)
    total.zero_()
    torch.cuda.synchronize()
    times = []
    for i in range(launches):
        t = time.perf_counter()
        launch(i + 1, rounds)
        times.append(time.perf_counter() - t)
    return times, int(total.item()) & (2**64 - 1)


def container_side(launches, rounds, blocks):
    job = ("#!/bin/bash\ncd /tmp\n"
           "/opt/cuda/bin/nvcc -ccbin g++ -std=c++14 -arch=sm_86 -I /work /work/layer_probe_main.cu -o /tmp/layer_probe "
           "> /tmp/build.log 2>&1 || { echo \"BUILDFAIL|$(tr '\\n|' '  ' < /tmp/build.log)\"; exit 3; }\n"
           f"/tmp/layer_probe {launches} {rounds} {blocks}\n")
    with open(os.path.join(WORK, "_job.sh"), "w", encoding="utf-8", newline="\n") as f:
        f.write(job)
    r = subprocess.run(["docker", "run", "--rm", "--gpus", "all", "-v", f"{WORK}:/work:ro", IMAGE, "bash", "/work/_job.sh"],
                       capture_output=True, text=True)
    times, total = [], None
    for ln in r.stdout.splitlines():
        part = ln.split("|")
        if part[0] == "PROBE":
            times.append(float(part[2]))
        elif part[0] == "PROBESUM":
            total = int(part[1])
        elif part[0] in ("BUILDFAIL", "PROBEFAIL"):
            print(ln)
    if r.returncode != 0:
        print("container exit", r.returncode, r.stderr[-300:])
    return times, total


def main():
    launches, rounds, blocks = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    print("GPU before:", vlib.gpu_state())
    med = {"windows": [], "container": []}
    sums = set()
    for rep in range(repeats):                      # alternate the two sides
        for side, fn in (("windows", windows_side), ("container", container_side)):
            times, total = fn(launches, rounds, blocks)
            sums.add(total)
            for i, s in enumerate(times):
                w.writerow(dict(side=side, repeat=rep, launch=i, seconds=f"{s:.6f}", launches=launches, rounds=rounds, blocks=blocks,
                                sum=total, started=time.strftime("%Y-%m-%d %H:%M:%S")))
            f.flush()
            if times:
                med[side].append(statistics.median(times))
                print(f"repeat {rep} {side:9s}: median {statistics.median(times):.4f} s per launch, min {min(times):.4f}, max {max(times):.4f}, "
                      f"total {sum(times):.3f} s over {len(times)} launches, sum {total}")
    if med["windows"] and med["container"]:
        a, b = statistics.median(med["windows"]), statistics.median(med["container"])
        print(f"\nmedian per launch: windows {a:.4f} s, container {b:.4f} s, container / windows = {b / a:.3f}")
    print("same sum on every run:", len(sums) == 1, sums)


if __name__ == "__main__":
    main()
