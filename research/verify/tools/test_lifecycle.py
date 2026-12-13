"""T17: creating and releasing the compiled kernels (Gpu objects) many times, including the error paths.

  L1  close() semantics: twice is harmless, a closed Gpu refuses to launch, `with` closes, an open Gpu is not
      disturbed when another one is closed, dropping the last reference releases without close().
  L2  error paths release what they had: a chunk the GPU refuses (after the module was loaded) and a kernel
      source that does not compile (after the NVRTC program was created), many times over.
  L3  many create / count / close cycles in three shapes: every count right, and the GPU memory in use and
      the process's own memory do not keep growing.

Usage: python test_lifecycle.py [cycles]      (default 150)
"""
import ctypes
import gc
import sys
import weakref

import torch
import vlib

mod = vlib.load_sieve()
log = vlib.Log("T17_lifecycle")
CYCLES = int(sys.argv[1]) if len(sys.argv) > 1 else 150
N, WANT = 10**6, 78498
SHAPES = [(mod.SEG_WORDS, mod.THREADS), (6128, 512), (1001, 96)]
# Release 76067142da67bc0b, which never released its NVRTC programs or CUDA modules, grew by 62 MB of process
# memory and 8 MB of GPU memory over the same 130 measured cycles (results/lifecycle_probe.txt); with the
# release in place both stay flat. The process limit is what catches that leak. Other programs on the
# desktop use the GPU too, so its figure wobbles and gets the same, looser-in-proportion limit.
GPU_LIMIT_MB, HOST_LIMIT_MB = 16, 16


def host_mb():
    """Private bytes of this process, in MB (Windows)."""
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                 "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                 "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                                                 "PrivateUsage")]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    get = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    handle = ctypes.WinDLL("kernel32").GetCurrentProcess
    handle.restype = ctypes.c_void_p
    assert get(handle(), ctypes.byref(c), c.cb)
    return c.PrivateUsage / 2**20


def gpu_used_mb():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def outcome(f):
    try:
        return f()
    except mod.SettingsError:
        return "SettingsError"
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:50]}"


# ---- L1: semantics of close()
g = mod.Gpu()
log.check("count before close", WANT, mod.count_primes(g, N), "published table", note="L1")
g.close()
log.check("second close()", "no error", outcome(lambda: g.close() or "no error"), "specification", note="L1")
log.check("count after close", "RuntimeError: this Gpu has been closed", outcome(lambda: mod.count_primes(g, N)),
          "specification", note="L1: a closed Gpu must refuse, not hand the driver a stale handle")
with mod.Gpu(6128, 512) as g2:
    log.check("count inside with", WANT, mod.count_primes(g2, N), "published table", note="L1")
log.check("closed after with", "RuntimeError: this Gpu has been closed", outcome(lambda: mod.count_primes(g2, N)),
          "specification", note="L1")
a, b = mod.Gpu(), mod.Gpu(1001, 96)
a.close()
log.check("other Gpu still works", WANT, mod.count_primes(b, N), "published table", note="L1: closing one leaves others alone")
ref = weakref.ref(b)
del b
gc.collect()
log.check("dropped without close", "released", "released" if ref() is None else "still alive", "specification", note="L1")
log.check("new Gpu after a drop", WANT, mod.count_primes(mod.Gpu(1001, 96), N), "published table", note="L1")

# ---- L2: error paths, repeated
before_gpu, before_host = gpu_used_mb(), host_mb()
bad = 0
for i in range(40):
    bad += outcome(lambda: mod.Gpu(30000, 1024)) != "SettingsError"             # refused after the module is loaded
    r = outcome(lambda: mod.Gpu(kernel="this is not CUDA source %(SEG_WORDS)d %(MAX_BATCH)d"))
    bad += not r.startswith("RuntimeError")                                      # refused by the compiler
log.check("80 failing constructions", 0, bad, "specification", note="L2: 40 refused chunks, 40 compile errors")
with mod.Gpu() as g3:
    log.check("count after failing constructions", WANT, mod.count_primes(g3, N), "published table", note="L2")
d_gpu, d_host = gpu_used_mb() - before_gpu, host_mb() - before_host
log.check("GPU memory after failing constructions", "within limit", "within limit" if d_gpu < GPU_LIMIT_MB else f"+{d_gpu:.0f} MB",
          "specification", note=f"L2: change {d_gpu:+.1f} MB, limit {GPU_LIMIT_MB} MB")
print(f"L2: 80 failing constructions, GPU memory {d_gpu:+.1f} MB, process memory {d_host:+.1f} MB", flush=True)

# ---- L3: many cycles
wrong = 0
samples = []
for i in range(CYCLES):
    sw, th = SHAPES[i % len(SHAPES)]
    g = mod.Gpu(sw, th)
    wrong += mod.count_primes(g, N) != WANT
    if i % 2:
        g.close()                     # explicit release
    del g                             # odd cycles: already closed; even cycles: released by dropping the reference
    if i % 10 == 9:
        gc.collect()
        samples.append((i + 1, gpu_used_mb(), host_mb()))
        print(f"cycle {i + 1}: GPU memory in use {samples[-1][1]:.0f} MB, process {samples[-1][2]:.0f} MB", flush=True)
log.check(f"{CYCLES} create/count/release cycles", 0, wrong, "published table", note="L3: wrong counts")
first, last = samples[1], samples[-1]                     # skip the first ten cycles (one-off allocations)
cycles = last[0] - first[0]
g_drift, h_drift = last[1] - first[1], last[2] - first[2]
log.check("GPU memory over the cycles", "within limit", "within limit" if g_drift < GPU_LIMIT_MB else f"+{g_drift:.0f} MB",
          "specification", note=f"L3: {g_drift:+.1f} MB over {cycles} cycles, limit {GPU_LIMIT_MB} MB")
log.check("process memory over the cycles", "within limit", "within limit" if h_drift < HOST_LIMIT_MB else f"+{h_drift:.0f} MB",
          "specification", note=f"L3: {h_drift:+.1f} MB over {cycles} cycles, limit {HOST_LIMIT_MB} MB")
print(f"L3: over cycles {first[0]}..{last[0]}: GPU memory {g_drift:+.1f} MB ({1024 * g_drift / cycles:+.1f} KB per cycle), "
      f"process memory {h_drift:+.1f} MB ({1024 * h_drift / cycles:+.1f} KB per cycle)", flush=True)
sys.exit(1 if log.done() else 0)
