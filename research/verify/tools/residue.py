"""Debug-only residue-class counter for test T16.

The timed program reports one number, the total. A total can hide two errors that cancel (one
prime missed, one composite counted). This module builds a DEBUG copy of the kernel source with
one inserted block: after all crossing-out is finished and before the program's own counting,
every chunk also counts its surviving bits separately for each of the 32 bit positions of a
word, and adds the 32 sums to a buffer. Nothing else is changed, and the host code that drives
the kernels is the unmodified count_primes() of the program under test.

Why bit positions: a 32-bit word holds 4 blocks of 30 numbers, i.e. 120 consecutive numbers, and
every chunk starts at a multiple of 120. So bit position b of any word always stands for the same
residue class modulo 120, and the 32 positions are exactly the 32 classes coprime to 30. This is
the check of Oliveira e Silva, Herzog and Pardi (Math. Comp. 83 (2014), section 1.3), who found
with it a wrong interval that their comparison of totals had passed.

The mapping from bit position to residue is written out here, not imported from the program.
"""
import torch

MARKER = "    __syncthreads();                            // all crossing-out is finished before counting\n"
INJECT = """    {   // DEBUG ONLY (test T16): surviving bits of this chunk, counted per bit position of a word.
        __shared__ u32 cls[32];
        if (threadIdx.x < 32) cls[threadIdx.x] = 0;
        __syncthreads();
        u64 left = g_end - first_bit;
        u32 nvalid = left < SEG_BITS ? (u32)left : SEG_BITS;      // bits that stand for numbers below N
        u32 mine[32];
        for (int b = 0; b < 32; b++) mine[b] = 0;
        for (u32 w = threadIdx.x; w * 32 < nvalid; w += threads) {
            u32 v = bits[w];
            if (w == 0 && first_bit == 0) v &= ~1u;               // the number 1
            u32 r = nvalid - w * 32;
            if (r < 32) v &= (1u << r) - 1;                       // bits at or above N
            for (int b = 0; b < 32; b++) mine[b] += (v >> b) & 1u;
        }
        for (int b = 0; b < 32; b++) if (mine[b]) atomicAdd(&cls[b], mine[b]);
        __syncthreads();
        if (threadIdx.x < 32)
            atomicAdd((unsigned long long *)%(CLS)dULL + threadIdx.x, (unsigned long long)cls[threadIdx.x]);
        __syncthreads();
    }
"""
# Negative control only: in one chunk, hide one prime and invent another. The total stays right.
SWAP = """    if (seg == %(SEG)dULL && threadIdx.x == 0) {   // NEGATIVE CONTROL ONLY (test T16)
        atomicAnd(&bits[%(WP)du], ~(1u << %(BP)du));
        atomicOr(&bits[%(WC)du], 1u << %(BC)du);
    }
    __syncthreads();
"""
RES30 = (1, 7, 11, 13, 17, 19, 23, 29)


def residue_of_bit(b):
    """The residue modulo 120 that bit position b of a word stands for."""
    return 30 * (b // 8) + RES30[b % 8]


def bit_of_number(x, span):
    """(chunk, word, bit) of a number x coprime to 30, for chunks of `span` numbers."""
    chunk, off = divmod(x, span)
    i = 8 * (off // 30) + RES30.index(off % 30)
    return chunk, i // 32, i % 32


class ResidueCounter:
    """A debug build for one chunk size that also returns the per-class counts of a run."""

    def __init__(self, mod, seg_words=None, threads=None, swap=None):
        """swap = (prime, composite): build the negative control that exchanges those two bits."""
        self.mod = mod
        self.seg_words = seg_words or mod.SEG_WORDS
        self.threads = threads or mod.THREADS
        self.span = self.seg_words * 120
        self.cls = torch.zeros(32, dtype=torch.int64, device="cuda")
        extra = ""
        if swap:
            (sp, wp, bp), (sc, wc, bc) = bit_of_number(swap[0], self.span), bit_of_number(swap[1], self.span)
            assert sp == sc, "both numbers must lie in the same chunk"
            extra = SWAP % {"SEG": sp, "WP": wp, "BP": bp, "WC": wc, "BC": bc}
        src = mod.KERNEL
        assert src.count(MARKER) == 1, "insertion point not found exactly once"
        inject = INJECT % {"CLS": self.cls.data_ptr()}
        self.gpu = mod.Gpu(self.seg_words, self.threads, kernel=src.replace(MARKER, MARKER + extra + inject))

    def run(self, n, **kw):
        """Count below n with the debug build. Returns (total as the program reports it,
        {residue mod 120: surviving bits in that class}). The classes hold what the bitmap holds:
        not 2, 3, 5, and not the pre-sieve primes, which the program adds on the host."""
        self.cls.zero_()
        total = self.mod.count_primes(self.gpu, n, **kw)
        torch.cuda.synchronize()
        per_bit = self.cls.cpu().tolist()
        return total, {residue_of_bit(b): int(v) for b, v in enumerate(per_bit)}
