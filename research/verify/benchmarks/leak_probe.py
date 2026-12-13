"""How much memory does creating Gpu objects without releasing them cost?  Usage: python leak_probe.py <program.py> [n]"""
import ctypes
import gc
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("sieve", sys.argv[1])
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 150


def host_mb():
    class C(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("pf", ctypes.c_ulong)] + [(f"f{i}", ctypes.c_size_t) for i in range(9)]
    c = C()
    c.cb = ctypes.sizeof(c)
    get = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    h = ctypes.WinDLL("kernel32").GetCurrentProcess
    h.restype = ctypes.c_void_p
    assert get(h(), ctypes.byref(c), c.cb)
    return c.f8 / 2**20


def gpu_mb():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


for i in range(n):
    g = s.Gpu()
    assert s.count_primes(g, 10**6) == 78498
    del g
    if i % 10 == 9:
        gc.collect()
        if i == 19:
            g0, h0 = gpu_mb(), host_mb()
print(f"{sys.argv[1]}: over creations 20..{n}: GPU memory {gpu_mb() - g0:+.1f} MB, process memory {host_mb() - h0:+.1f} MB")
