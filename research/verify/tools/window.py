"""Test-only "window" harness: run only the last batches of a count, at their true offsets.

A full count to 10^15 takes the better part of an hour, so bounds that high cannot be tested by the
hundred. But the program keeps only ONE piece of state from batch to batch: nxt[], the next
multiplier of every bucket prime (everything else is recomputed per batch). So a window run

  1. lets the unmodified count_primes() of the program drive everything,
  2. swallows the kernel launches of all batches before the window, and
  3. just before the first launched batch, writes into nxt[] the state those batches would have
     left: for each bucket prime p, the smallest multiplier m >= max(p, ceil(L / p)) that is coprime
     to 30 (L = first number of the window), the distance from m to the next multiplier coprime to
     30030, and that multiplier's wheel position.

Component test C7 checks on the device that this is exactly the state the kernels leave after every
batch, and test_window.py checks that window runs reproduce full runs bit for bit where both are
affordable. The kernels, their arguments and all host tables in a window run are the real ones.

The returned count covers the chunks from the window's first batch to N, plus the small primes the
host adds back (2, 3, 5 and the pre-sieve primes), exactly as count_primes() returns it.
"""
import ctypes
import math
import numpy as np
import torch

_W = np.array([r for r in range(30030) if math.gcd(r, 30030) == 1], dtype=np.int64)
_WIDX = np.zeros(30030, dtype=np.uint64)
_WIDX[_W] = np.arange(len(_W), dtype=np.uint64)
_TO30 = np.array([next(d for d in range(30) if math.gcd(r + d, 30) == 1) for r in range(30)], dtype=np.int64)
_TO30030 = np.zeros(30030, dtype=np.int64)          # distance from residue r to the next residue coprime to 30030
for _r in range(30029, -1, -1):
    _TO30030[_r] = 0 if math.gcd(_r, 30030) == 1 else (_TO30030[_r + 1] + 1 if _r < 30029 else 2)   # 30029 is coprime; 30030+1 follows


def state_at(primes, lo):
    """Exact nxt[] for a batch that starts at number lo (a multiple of 30), for the given bucket primes."""
    p = primes.astype(np.int64)
    m = np.maximum(p, -(-lo // p))
    m = m + _TO30[m % 30]
    dm = _TO30030[m % 30030]
    wi = _WIDX[(m + dm) % 30030]
    assert np.all(m < 2**43) and np.all(dm < 32)
    return m.astype(np.uint64) | (dm.astype(np.uint64) << np.uint64(43)) | (wi << np.uint64(48))


class WindowGpu:
    """Wraps the program's Gpu object; launches only batches whose first number is >= first_number."""

    def __init__(self, gpu, first_number, on_launch=None):
        self._gpu, self._first, self._on = gpu, first_number, on_launch
        self._names = {getattr(gpu, n).value: n for n in ("sieve", "prep", "bucket_count", "bucket_scan", "bucket_scatter")}
        self._lo = 0
        self.launched_batches = 0
        self.skipped_batches = 0
        self._seeded = False
        self.starts = []

    def __getattr__(self, name):
        return getattr(self._gpu, name)

    def launch(self, func, blocks, threads, params, shmem=0):
        name, a = self._names[func.value], params[1]
        if name == "prep":
            self._lo = a[2].value
        elif name in ("bucket_count", "bucket_scatter"):
            self._lo = a[3].value
        elif name == "sieve":
            self._lo = a[9].value * self._gpu.span
            self.starts.append(self._lo)
        if self._lo < self._first:
            self.skipped_batches += name == "sieve"
            return
        if name == "bucket_count" and not self._seeded:
            self._seeded = True
            if self._lo > 0:
                count = a[1].value
                primes = np.empty(count, dtype=np.uint32)
                torch.cuda.synchronize()
                dtoh = self._gpu.cuda.cuMemcpyDtoH_v2
                dtoh.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t]
                assert dtoh(primes.ctypes.data_as(ctypes.c_void_p), ctypes.c_ulonglong(a[0].value), primes.nbytes) == 0
                st = np.ascontiguousarray(state_at(primes, self._lo))
                htod = self._gpu.cuda.cuMemcpyHtoD_v2
                htod.argtypes = [ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_size_t]
                assert htod(ctypes.c_ulonglong(a[2].value), st.ctypes.data_as(ctypes.c_void_p), st.nbytes) == 0
        if self._on:
            self._on("before", name, blocks, threads, params)
        self._gpu.launch(func, blocks, threads, params, shmem)
        self.launched_batches += name == "sieve"
        if self._on:
            self._on("after", name, blocks, threads, params)


def batch_starts(mod, gpu, n, **kw):
    """First number of every batch of a count to n, found by a dry run that launches nothing."""
    w = WindowGpu(gpu, float("inf"))
    mod.count_primes(w, n, **kw)
    return w.starts
