"""What does one atomic add per block cost when the counter is in mapped host memory?

CUDASieve's small sieve ends every block with atomic adds to counters that live in host memory mapped
into the GPU's address space (cudaHostAllocMapped).  This probe launches <blocks> blocks of 256 threads
that do nothing else than one such add, with the counter (a) in device memory and (b) in mapped host
memory, natively on Windows and in the CUDASieve container.  Same kernel source on both sides
(cudasieve/layer_probe_kernel.cu, kernel probe_atomic).

Usage: python layer_probe_atomic.py <launches> <blocks>
Appends to results/layer_probe_atomic.csv and prints medians.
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
OUT = os.path.join(vlib.RESULTS, "layer_probe_atomic.csv")
FIELDS = ["side", "counter", "launch", "seconds", "blocks", "value", "started"]


def windows_side(launches, blocks):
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
    # Mapped host memory through the driver API (what cudaHostAllocMapped does underneath).
    host, mapped = ctypes.c_void_p(), ctypes.c_void_p()
    cuda.cuMemHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    cuda.cuMemHostGetDevicePointer_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    code = cuda.cuMemHostAlloc(ctypes.byref(host), 8, 0x02)            # CU_MEMHOSTALLOC_DEVICEMAP
    assert code == 0, f"cuMemHostAlloc error {code}"
    code = cuda.cuMemHostGetDevicePointer_v2(ctypes.byref(mapped), host, 0)
    assert code == 0, f"cuMemHostGetDevicePointer error {code}"
    cell = ctypes.cast(host, ctypes.POINTER(ctypes.c_uint64))
    out = []
    for kind, ptr in (("device", dev.data_ptr()), ("mapped", mapped.value)):
        for i in range(-1, launches):                                  # launch -1 is the warm-up
            if kind == "mapped":
                cell[0] = 0
            else:
                dev.zero_()
            torch.cuda.synchronize()
            arg = ctypes.c_void_p(ptr)
            arr = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(arg), ctypes.c_void_p))
            t = time.perf_counter()
            code = cuda.cuLaunchKernel(func, blocks, 1, 1, 256, 1, 1, 0, None, arr, None)
            assert code == 0, code
            torch.cuda.synchronize()
            secs = time.perf_counter() - t
            value = cell[0] if kind == "mapped" else int(dev.item())
            if i >= 0:
                out.append((kind, i, secs, value))
    return out


def container_side(launches, blocks):
    job = ("#!/bin/bash\ncd /tmp\n"
           "/opt/cuda/bin/nvcc -ccbin g++ -std=c++14 -arch=sm_86 -I /work /work/layer_probe_atomic_main.cu -o /tmp/probe_atomic "
           "> /tmp/build.log 2>&1 || { echo \"BUILDFAIL|$(tr '\\n|' '  ' < /tmp/build.log)\"; exit 3; }\n"
           f"/tmp/probe_atomic {launches} {blocks}\n")
    with open(os.path.join(WORK, "_job.sh"), "w", encoding="utf-8", newline="\n") as f:
        f.write(job)
    r = subprocess.run(["docker", "run", "--rm", "--gpus", "all", "-v", f"{WORK}:/work:ro", IMAGE, "bash", "/work/_job.sh"],
                       capture_output=True, text=True)
    out = []
    for ln in r.stdout.splitlines():
        part = ln.split("|")
        if part[0] == "ATOMIC":
            out.append((part[1], int(part[2]), float(part[3]), int(part[4])))
        else:
            print(ln)
    if r.returncode != 0:
        print("container exit", r.returncode, r.stderr[-300:])
    return out


def main():
    launches, blocks = int(sys.argv[1]), int(sys.argv[2])
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    print("GPU before:", vlib.gpu_state())
    for side, fn in (("windows", windows_side), ("container", container_side)):
        rows = fn(launches, blocks)
        for kind, i, secs, value in rows:
            w.writerow(dict(side=side, counter=kind, launch=i, seconds=f"{secs:.6f}", blocks=blocks, value=value,
                            started=time.strftime("%Y-%m-%d %H:%M:%S")))
        f.flush()
        for kind in ("device", "mapped"):
            v = [r[2] for r in rows if r[0] == kind]
            good = all(r[3] == blocks for r in rows if r[0] == kind)
            if v:
                m = statistics.median(v)
                print(f"{side:9s} counter in {kind:6s} memory: median {m:.4f} s for {blocks} blocks = {m / blocks * 1e6:.3f} microseconds per block "
                      f"(min {min(v):.4f}, max {max(v):.4f}, {len(v)} launches, counter value {'correct' if good else 'WRONG'})")


if __name__ == "__main__":
    main()
