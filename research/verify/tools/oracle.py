"""Debug-only bitmap oracle for test T05.

The timed program never copies a bitmap to the host. This module builds a DEBUG copy of its kernel
source with one inserted block: after all crossing-out is finished and before counting, a chunk
that is on a selection list copies its bitmap to a buffer. Nothing else is changed, and the host
code that drives the kernels is the unmodified count_primes() of the program under test.

The decoding of bits to numbers and the reference primes below are written independently of the
GPU program: they do not import its wheel tables or formulas.
"""
import math
import numpy as np
import torch

MARKER = "    __syncthreads();                            // all crossing-out is finished before counting\n"
INJECT = """    {   // DEBUG ONLY (test T05): copy the finished bitmap of selected chunks to a host-visible buffer.
        __shared__ int dump_slot;
        const unsigned long long *sel = (const unsigned long long *)%(SEL)dULL;   // sel[0] = how many, then chunk numbers
        if (threadIdx.x == 0) {
            int found = -1, cnt = (int)sel[0];
            for (int i = 0; i < cnt; i++) if (sel[1 + i] == seg) found = i;
            dump_slot = found;
        }
        __syncthreads();
        if (dump_slot >= 0) {
            u32 *dump = (u32 *)%(DUMP)dULL + (size_t)dump_slot * SEG_WORDS;
            for (u32 w = threadIdx.x; w < SEG_WORDS; w += threads) dump[w] = bits[w];
        }
        __syncthreads();
    }
"""
# The 8 residues mod 30 that are coprime to 30, written out here rather than imported.
RES = np.array([1, 7, 11, 13, 17, 19, 23, 29], dtype=np.int64)


class Oracle:
    """A debug build for one chunk size that can hand back the bitmaps of up to `cap` chunks per run."""

    def __init__(self, mod, seg_words=None, threads=None, cap=1024, kernel_src=None):
        self.mod = mod
        self.seg_words = seg_words or mod.SEG_WORDS
        self.threads = threads or mod.THREADS
        self.seg_bits = self.seg_words * 32
        self.span = self.seg_bits // 8 * 30
        self.cap = cap
        self.sel = torch.zeros(cap + 1, dtype=torch.int64, device="cuda")
        self.dump = torch.zeros(cap * self.seg_words, dtype=torch.int32, device="cuda")
        src = kernel_src or mod.KERNEL            # kernel_src: a deliberately broken source, for the negative controls only
        assert src.count(MARKER) == 1, "insertion point not found exactly once"
        inject = INJECT % {"SEL": self.sel.data_ptr(), "DUMP": self.dump.data_ptr()}
        self.gpu = mod.Gpu(self.seg_words, self.threads, kernel=src.replace(MARKER, MARKER + inject))

    def run(self, n, chunks, **kw):
        """Count below n with the debug build; return (count, bitmaps[len(chunks), seg_words] as uint32)."""
        chunks = [int(c) for c in chunks]
        assert 0 < len(chunks) <= self.cap
        self.sel[0] = len(chunks)
        self.sel[1:1 + len(chunks)] = torch.tensor(chunks, dtype=torch.int64)
        self.dump.fill_(0x5A5A5A5A)                       # a recognisable value: a chunk that was never copied shows up
        total = self.mod.count_primes(self.gpu, n, **kw)
        torch.cuda.synchronize()
        got = self.dump[: len(chunks) * self.seg_words].cpu().numpy().view(np.uint32).reshape(len(chunks), self.seg_words)
        return total, got.copy()


_base = {"limit": 0, "primes": np.zeros(0, dtype=np.int64)}


def base_primes(limit):
    """All primes <= limit, plain sieve, cached."""
    if limit > _base["limit"]:
        limit = max(limit, 2 * _base["limit"], 1000)
        s = np.ones(limit + 1, dtype=bool)
        s[:2] = False
        for i in range(2, math.isqrt(limit) + 1):
            if s[i]:
                s[i * i :: i] = False
        _base["limit"], _base["primes"] = limit, np.nonzero(s)[0].astype(np.int64)
    return _base["primes"]


def is_prime_block(lo, hi):
    """Boolean array a with a[i] = (lo + i is prime), for lo <= number < hi. Plain segmented sieve of
    Eratosthenes over all integers: every base prime up to sqrt(hi) crosses out its multiples from p*p."""
    a = np.ones(hi - lo, dtype=bool)
    for p in base_primes(math.isqrt(hi - 1) + 1).tolist():
        if p * p >= hi:
            break
        start = max(p * p, -(-lo // p) * p)
        a[start - lo :: p] = False
    if lo < 2:
        a[: 2 - lo] = False
    return a


def decode(words):
    """Bitmap words of one chunk -> boolean array over its wheel bits (bit i of the chunk)."""
    return np.unpackbits(words.view(np.uint8), bitorder="little").astype(bool)


def numbers_of_bits(chunk, span, seg_bits):
    """The number each wheel bit of a chunk stands for: 30 numbers per byte, residues 1,7,...,29."""
    i = np.arange(seg_bits, dtype=np.int64)
    return chunk * span + 30 * (i // 8) + RES[i % 8]
