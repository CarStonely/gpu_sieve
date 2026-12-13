"""GPU prime sieve v5: count the primes below N on an NVIDIA GPU.

Usage:
    python gpu_sieve5.py [N] [--groups G] [--large L] [--batch B] ...
    python gpu_sieve5.py 1e13          # primes below 10 trillion

The result is the number of primes p < N, for any whole number N from 0 to
10^15. README.md has measured timings (about a second for 10^12 on an RTX 3070
Ti) and research/verify has the tests, the measurements and the correctness
argument.


THE IDEA
--------
This is a segmented Sieve of Eratosthenes. The numbers below N are cut into
"chunks" small enough to live in the GPU's fastest memory. For every chunk we
start with "every number might be prime", cross out the multiples of every
prime up to sqrt(N), and count what is left.


VOCABULARY (GPU)
----------------
thread        One tiny worker. Thousands run at once.
warp          32 threads that execute the same instruction at the same time.
              A thread's position inside its warp is its "lane" (0-31). If the
              threads of a warp want to do different things, the warp does them
              one after another, which is slow; so loops here are written to
              have the same length for every lane ("lockstep").
block         A group of threads (here up to 1,024) that share a small, very
              fast scratch memory called shared memory. One block = one chunk.
kernel        A function that runs on the GPU, once per thread.
SM            "Streaming multiprocessor": one of the GPU's core clusters (the
              3070 Ti has 48). Each runs one or more blocks at a time.
atomic        An update that cannot be torn by another thread updating the same
              word at the same moment (atomicAnd, atomicAdd).


VOCABULARY (SIEVE)
------------------
wheel         Only numbers not divisible by 2, 3 or 5 are stored. In every 30
              consecutive numbers just 8 qualify: those that leave remainder
              1, 7, 11, 13, 17, 19, 23 or 29. So 30 numbers cost 8 bits.
wheel bit     The bit of a number n in a chunk that starts at lo (a multiple of
              30) is floor(4 * (n - lo) / 15). That one formula maps the 8
              residues of each block of 30 onto bits 0-7 of each byte.
chunk         SEG_WORDS 32-bit words of shared memory = SEG_BITS wheel bits
              = SPAN consecutive numbers (SPAN = SEG_BITS / 8 * 30).
run           The multiples of a prime p that survive the wheel are p*m with m
              itself not divisible by 2, 3 or 5. Grouped by m mod 30 they form
              8 "runs". Inside one run consecutive multiples are 30*p numbers
              apart, which is exactly 8*p wheel bits.
batch         Up to MAX_BATCH consecutive chunks handled by one round of kernel
              launches.


THE PRIMES ARE SPLIT INTO FOUR CLASSES
--------------------------------------
1. 2, 3, 5            Never stored (the wheel).
2. Pattern primes     7 up to 47 by default. Their combined crossing-out
                      pattern repeats, so it is precomputed once and stamped
                      into each chunk ("pre-sieve"). Nothing is crossed out one
                      bit at a time.
3. Medium primes      Up to 7/8 of the number of bits in a chunk. They hit
                      every chunk about once or more, so each chunk crosses them out
                      itself. They are packed into "work items" and dealt out
                      to the chunk's warps so every warp has equal work.
4. Large primes       Everything above. They hit a given chunk rarely, so
                      making every chunk look at every large prime would be
                      wasted work. Instead, once per batch, each large prime
                      walks its own multiples and drops each hit into the
                      "bucket" of the chunk it lands in. A chunk then just
                      applies its bucket.


ONE BATCH, STEP BY STEP
-----------------------
prep            For every medium prime p: (first number of the batch - 1)
                mod p, stored in the prime's record. Lets a chunk find its
                first multiple with 32-bit arithmetic.
bucket_count    Large primes: count the hits each chunk will receive.
bucket_scan     Turn those counts into the position where each chunk's bucket
                starts (a running total).
bucket_scatter  Large primes again: store every hit in its chunk's bucket.
sieve           One block per chunk: stamp patterns, apply the bucket, cross
                out medium primes, count the survivors.


WHY IT IS BUILT THIS WAY (all of these were measured, not assumed)
------------------------------------------------------------------
* No 64-bit division per prime per chunk. An earlier version divided the
  chunk's start by every medium prime in every chunk; that set-up cost more
  than the crossing-out. Now `prep` does it once per batch.
* No division by a prime inside the sieve kernel at all. What is left per
  prime per chunk (one 32-bit remainder and a loop bound) is done by
  multiplying with a reciprocal floor(2^32 / p) that the host works out once;
  see div_inv / mod_inv. Likewise the 64-bit remainder each pattern group
  needs is taken by one thread per chunk instead of by all of them.
  Measured gain: about 3% (1.06 -> 1.02 s at 10^12, 15.2 -> 14.85 s at 10^13).
* A lean per-prime set-up. A profile showed that set-up, which crosses out
  nothing, was about a fifth of the sieve kernel's instructions. Three trims:
  once a chunk lies beyond the square of the largest medium prime, the "has
  this prime started?" tests are skipped; 1/p mod 30 comes from the host, in
  the prime's record; and the walk type keeps its wheel gaps in a rotating
  register. Measured gain: 3 to 5%.
* Lockstep loops. Letting each thread run loops of its own length made warps
  fall out of step and was several times slower than the work itself.
* Balanced work items. Small primes have far more multiples than big ones.
  If warps got primes in plain order, one warp would be busy long after the
  others finished. The host deals the work out evenly instead.
* 96 KB chunks with 1,024 threads beat two 48 KB chunks per SM: half as many
  chunks means half the per-chunk set-up, and fewer primes need buckets.
* Large-prime hits on multiples of 7, 11 or 13 are never stored: the first
  pattern has already cleared them. That removes 28% of the bucket traffic.
* Locked (atomic) updates cost the same here as plain ones, so every update
  is atomic and no ordering between warps is needed.
* One 16-byte record per medium prime (prime, reciprocal, prep value, 1/p mod
  30) instead of separate arrays: one memory instruction per item per lane
  instead of two or three. The sieve kernel waits on memory, not arithmetic,
  so fewer loads matter more than fewer bytes.
* A warp asks for the next work item's table entry while it works on the
  current one, and the walk type's loop bound comes from the host in spare
  bits of that entry instead of being computed per item.
* Bucket entries are read four at a time and pattern words four at a time.
* bucket_count steps along a wheel of 30030 (a table of 5,760 one-byte gaps),
  so it never visits the multiples of 7, 11 and 13 at all. bucket_scatter
  deliberately does not: it is limited by its two memory operations per hit,
  and a table look-up there was a third (25% slower). Scatter keeps the plain
  walk and saves, per prime, the distance to the next 30030-wheel position
  for the count kernel.
* bucket_scan requests eight counts before it uses the first.
* Primes from 7/8 of the chunk's bit count go through buckets (was: the full
  bit count). Worth 1.7% at 10^12, 0.2% at 10^13, nothing at 10^14.

Tried and dropped because they measured slower or no faster: testing a bit
before updating it, fixed-size buckets, one-pass buckets with a shared counter
per chunk, interleaving the 8 runs, warps taking work items from a shared
queue instead of fixed columns, loading each item's prime data (not just its
table entry) one item early, a wheel of 210 for the four-per-warp type,
branch-free four-phase loops, 32-bit "has this prime started?" tests, the
30030 wheel in bucket_scatter, and keeping each prime's position per block
from chunk to chunk instead of recomputing it (per-block state does not fit
the cache: 19% to 55% slower).
Work-item type 1 is correct but no faster, so it is off by default (--t1 0).


HOW THE GPU CODE GETS COMPILED
------------------------------
The CUDA source is the KERNEL string below. It is compiled at start-up with
NVRTC (NVIDIA's runtime compiler, which ships inside PyTorch) and launched
through the CUDA driver library (nvcuda.dll), both called with ctypes. PyTorch
is used only to create the GPU context and to allocate GPU memory. This file
is Windows-specific because of those two DLL names.
"""
import argparse
import ctypes
import decimal
import heapq
import math
import operator
import os
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

# ----------------------------------------------------------------------------
# Tunable settings. The defaults are the fastest found on an RTX 3070 Ti.
# ----------------------------------------------------------------------------

# Largest bound accepted. Counts have been checked against independent programs
# up to here; the 32-bit offsets inside a batch would allow about 3 * 10^15
# with the default settings, but nothing above this limit has been tested.
MAX_N = 10**15

# Size of one chunk in 32-bit words. 24512 words is just under 96 KB, close to
# the most shared memory one block can have on this GPU generation. (SPAN, the
# numbers one chunk covers, is 120 * SEG_WORDS: always a multiple of 30.)
SEG_WORDS = 24512

# Threads per chunk (per block of the sieve kernel). Must be a multiple of 32
# (whole warps); 1024 is the CUDA maximum for one block.
THREADS = 1024

# Most chunks per batch. bucket_scan gives every chunk of the batch one thread
# of a single block, and a block has at most 1024 threads.
MAX_BATCH = 1024

# Threads per block in the bucket kernels. They need no shared chunk, so three
# blocks of 512 fill an SM (1,536 threads) where one block of 1,024 would not.
BUCKET_THREADS = 512

# Threads per block in the prep kernel (one thread per medium prime).
PREP_THREADS = 256

# Most bytes the bucket buffer of one batch may take. With the default
# settings it needs a few hundred MB; a very low --large sends nearly all
# primes through buckets, and the batch is then made smaller to stay under
# this. (On Windows a buffer that does not fit the card is not refused: it
# silently spills into main memory and everything slows to a crawl.)
MAX_BUCKET_BYTES = 2 << 30

# After a count, memory PyTorch is holding for reuse is handed back to the
# driver once it exceeds this. Without it, counting many different bounds in
# one process keeps a differently sized bucket buffer from every call.
MAX_CACHED_BYTES = 3 << 30

# The 8 remainders mod 30 that are not divisible by 2, 3 or 5.
WHEEL = (1, 7, 11, 13, 17, 19, 23, 29)

# Pre-sieve pattern groups, in order; --groups picks how many to use. Each
# group of three primes gets one repeating pattern. Group 1 is always used:
# the bucket kernels rely on multiples of 7, 11 and 13 being cleared already.
GROUPS = [(7, 11, 13), (17, 19, 23), (29, 31, 37), (41, 43, 47),
          (53, 59, 61), (67, 71, 73), (79, 83, 89), (97, 101, 103)]
DEFAULT_GROUPS = 4

# Which work-item type a medium prime gets (see build_items and the kernel).
T1 = 0             # primes below this: type 1, one prime shared by a whole warp (off)
T2 = 600           # primes below this: type 2, four primes per warp
WALK = 20000       # primes from here on: type 4; in between: type 3

# Work-item types. The same numbers are #defined in the kernel source.
ITEM_END, ITEM_SHARED, ITEM_QUAD, ITEM_RUNS, ITEM_WALK = 0, 1, 2, 3, 4

# Marks an unused prime slot in a work item. Its square is far beyond any
# chunk, so the kernel's "has this prime started yet?" test rejects it.
NO_PRIME = 0xFFFFFFFF

# The two libraries called directly (see "How the GPU code gets compiled" above).
# Both names are Windows-specific.
NVRTC_DLL = "nvrtc64_120_0.dll"    # NVIDIA's runtime compiler, in PyTorch's lib folder
CUDA_DLL = "nvcuda.dll"            # the CUDA driver API, installed with the GPU driver

# ----------------------------------------------------------------------------
# The GPU code (CUDA C++). This is a Python %-format string: %(NAME)d is filled
# in at compile time, and the C modulo operator has to be written as %%.
# ----------------------------------------------------------------------------
KERNEL = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

#define SEG_WORDS %(SEG_WORDS)d                // 32-bit words in one chunk
#define SEG_BITS  (SEG_WORDS * 32)             // wheel bits in one chunk
#define SPAN      (SEG_BITS / 8 * 30)          // numbers covered by one chunk
#define MAX_BATCH %(MAX_BATCH)d                // most chunks in one batch

// The 8 wheel residues 1,7,11,13,17,19,23,29 packed one per byte, and the gaps
// between neighbouring residues (6,4,2,4,2,4,6,2) packed one per 4 bits. Small
// lookup tables kept in a register are faster than tables in memory.
#define WHEEL 0x1D1713110D0B0701ULL
#define GAPS  0x26424246u

// Work-item types (must match ITEM_* in the Python code).
#define ITEM_END    0
#define ITEM_SHARED 1
#define ITEM_QUAD   2
#define ITEM_RUNS   3
#define ITEM_WALK   4

// k-th wheel residue (k = 0..7), and the gap from it to the next one.
__device__ __forceinline__ u32 wres(u32 k) { return (u32)(WHEEL >> (8 * k)) & 0xFFu; }
__device__ __forceinline__ u32 wgap(u32 k) { return (GAPS >> (4 * k)) & 15u; }
// For a multiplier residue m (0..29): low 3 bits = distance up to the next wheel
// residue, high 5 bits = 4 * (index of that residue).
static const unsigned char WALK_TAB[30] = {
    1, 0, 37, 36, 35, 34, 33, 32, 67, 66, 65, 64, 97, 96, 131,
    130, 129, 128, 161, 160, 195, 194, 193, 192, 229, 228, 227, 226, 225, 224};

// ---- Division without dividing ----
// A GPU has no fast integer divide: x / p with a p only known at run time
// compiles to a few dozen instructions, against a handful for a multiply. So
// for every divisor that is used again and again the host works out
//   inv = floor(2^32 / p)
// once. Then the upper 32 bits of the 64-bit product x * inv are either the
// true quotient floor(x / p) or one less, never anything else:
//   x * inv / 2^32  <=  x / p                    (inv was rounded down)
//   x * inv / 2^32  >   x / p - x / 2^32  >  x / p - 1
// One comparison repairs the "one less" case. Valid for any 32-bit x and any
// p from 2 up to 2^31.
__device__ __forceinline__ u32 div_inv(u32 x, u32 p, u32 inv) {        // floor(x / p)
    u32 q = __umulhi(x, inv);
    return x - q * p >= p ? q + 1u : q;
}
__device__ __forceinline__ u32 mod_inv(u32 x, u32 p, u32 inv) {        // x mod p
    u32 r = x - __umulhi(x, inv) * p;
    return r >= p ? r - p : r;
}

// ============================================================================
// Bucket sieve for large primes. Runs once per batch, in three kernels.
//
// One thread owns one large prime p. nxt[k] remembers, from batch to batch, the
// next multiplier m for prime k: m is not divisible by 2, 3 or 5, and p*m is
// the prime's next multiple that the wheel stores. Walking the multiples means
// stepping m through the wheel residues: m += gap, so the number p*m moves on
// by p*gap.
//
// nxt[k] packs three things: bits 0-42 hold m; bits 43-47 hold dm, the distance
// from m to the next multiplier that is also not divisible by 7, 11 or 13; and
// bits 48-63 hold the position of m + dm in the wheel of 30030. bucket_scatter
// walks from m with the wheel of 30 and skips 7, 11, 13 with counters;
// bucket_count starts at m + dm and steps through a table of 30030-wheel gaps.
// Both visit the same hits. (Scatter starts at m, not m + dm, on purpose: it
// keeps neighbouring primes of a warp close together, which keeps their stores
// in the same cache lines.)
//
// The same walk is done twice. bucket_count only counts how many hits land in
// each chunk; bucket_scan turns the counts into bucket positions; and
// bucket_scatter repeats the walk and stores the hits. Counting first means
// the buckets sit back to back in one buffer, with no gaps and no overflow.
// ============================================================================

// ---- Step 1: count the hits per chunk, for this block of primes ----
//   primes, count  the large primes
//   nxt            next multiplier per prime (read only here)
//   batch_lo       first number of the batch
//   batch_span     how many numbers the batch covers (fits in 32 bits)
//   batch          chunks in the batch
//   cnt            out: cnt[block * batch + chunk] = hits from this block's primes
//   wheel_tab      the 30030 wheel: 5,760 one-byte gaps, then each residue's position
extern "C" __global__ void bucket_count(const u32 *primes, int count, const u64 *nxt,
                                        u64 batch_lo, u32 batch_span, int batch,
                                        u32 *cnt, const unsigned char *wheel_tab)
{
    // One counter per chunk, in shared memory, cleared first.
    __shared__ u32 hits[MAX_BATCH];
    __shared__ u32 gaps[1440];                       // the 5,760 one-byte gaps, as words
    for (int i = threadIdx.x; i < 1440; i += blockDim.x) gaps[i] = ((const u32 *)wheel_tab)[i];
    for (int s = threadIdx.x; s < batch; s += blockDim.x) hits[s] = 0;
    __syncthreads();

    // Thread -> prime. Threads past the end of the list reuse the last prime
    // (so the loads stay valid) but are switched off through "ok" below.
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    bool have = k < count;
    int k_safe = have ? k : count - 1;
    u32 p = primes[k_safe];

    // Lockstep: every lane loops as often as the warp's smallest prime (lane 0;
    // the list is ascending) could need. A prime p has at most
    // batch_span * 8/30 / p + 8 stored multiples in the batch (8 per full turn of
    // the wheel, at most 8 more in a partial turn); the +9 also covers rounding down.
    // trips2 is the same bound for the 30030 wheel (5,760 residues per turn).
    u32 p0 = __shfl_sync(0xFFFFFFFFu, p, 0);
    u32 trips = (u32)(((u64)batch_span * 8) / ((u64)p0 * 30)) + 9;
    u32 trips2 = (u32)(((u64)batch_span * 5760) / ((u64)p0 * 30030)) + 34;
    if (trips2 < trips) trips = trips2;

    u64 state = nxt[k_safe];
    u64 m = (state & 0x7FFFFFFFFFFull) + (u32)((state >> 43) & 31u);   // next multiplier: m + dm
    u64 n = (u64)p * m;                              // and its multiple
    bool ok = have && n < batch_lo + batch_span;     // does it land in this batch at all?
    u32 d = ok ? (u32)(n - batch_lo) : batch_span;   // offset inside the batch (or "done")
    u32 pos = (u32)(state >> 48);                    // its position in the 30030 wheel

    // A multiple p*m with m divisible by 7, 11 or 13 has already been cleared
    // by the first pre-sieve pattern, so it is not worth a bucket entry: the
    // walk visits only multipliers coprime to 30030, stepping through gaps.

    for (u32 t = 0; t < trips; t++)
        if (d < batch_span) {
            atomicAdd(&hits[d / SPAN], 1u);          // d / SPAN = chunk index
            u32 g = ((const unsigned char *)gaps)[pos];   // step to the next multiplier
            d += p * g; pos = pos + 1u == 5760u ? 0u : pos + 1u;
        }
    __syncthreads();
    for (int s = threadIdx.x; s < batch; s += blockDim.x) cnt[blockIdx.x * batch + s] = hits[s];
}

// ---- Step 2: running totals -> where each (block of primes, chunk) writes ----
// A single block; thread s handles chunk s.
//   cnt        counts from bucket_count
//   nblocks    blocks of primes that bucket_count ran
//   offs       out: offs[block * batch + chunk] = first bucket slot for that pair,
//              counted from the start of the chunk's bucket
//   seg_start  out: seg_start[chunk] = where the chunk's bucket begins;
//              seg_start[batch] = total number of hits
extern "C" __global__ void bucket_scan(const u32 *cnt, int nblocks, int batch,
                                       u32 *offs, u32 *seg_start)
{
    __shared__ u32 tot[MAX_BATCH + 1];
    int s = threadIdx.x;

    // Inside one chunk: each block of primes writes after the blocks before it.
    u32 run = 0;
    if (s < batch) {
        // Eight reads are issued before the first is used, so their waits overlap.
        int b = 0;
        for (; b + 8 <= nblocks; b += 8) {
            const u32 *q = cnt + (size_t)b * batch + s;
            u32 *o = offs + (size_t)b * batch + s;
            u32 v0 = q[0], v1 = q[batch], v2 = q[2 * batch], v3 = q[3 * batch];
            u32 v4 = q[4 * batch], v5 = q[5 * batch], v6 = q[6 * batch], v7 = q[7 * batch];
            o[0] = run; run += v0;
            o[batch] = run; run += v1;
            o[2 * batch] = run; run += v2;
            o[3 * batch] = run; run += v3;
            o[4 * batch] = run; run += v4;
            o[5 * batch] = run; run += v5;
            o[6 * batch] = run; run += v6;
            o[7 * batch] = run; run += v7;
        }
        for (; b < nblocks; b++) {
            u32 v = cnt[b * batch + s];
            offs[b * batch + s] = run;
            run += v;
        }
    }
    if (s < batch) tot[s] = run;                     // total hits of chunk s
    __syncthreads();

    // Across chunks: chunk s starts after all earlier chunks. One thread does
    // this short serial pass (it is about 1 percent of the run time).
    if (s == 0) {
        u32 acc = 0;
        for (int i = 0; i < batch; i++) { u32 t = tot[i]; tot[i] = acc; acc += t; }
        tot[batch] = acc;
        seg_start[batch] = acc;
    }
    __syncthreads();

    // bucket_scatter adds the chunk's start to its offsets itself.
    if (s < batch) seg_start[s] = tot[s];
}

// ---- Step 3: repeat the walk and store every hit in its chunk's bucket ----
// Same walk as bucket_count (it must visit exactly the same hits). A bucket
// entry is the hit's wheel-bit position inside its chunk.
//   offs    from bucket_scan
//   bucket  out: all buckets of the batch, back to back
//   nxt     updated so the next batch continues where this one stopped
extern "C" __global__ void bucket_scatter(const u32 *primes, int count, u64 *nxt,
                                          u64 batch_lo, u32 batch_span, int batch,
                                          const u32 *seg_start, const u32 *offs, u32 *bucket,
                                          const unsigned char *wheel_tab)
{
    // slot[s] = next free position in chunk s's bucket, for this block of primes.
    __shared__ u32 slot[MAX_BATCH];
    for (int s = threadIdx.x; s < batch; s += blockDim.x)
        slot[s] = offs[blockIdx.x * batch + s] + seg_start[s];
    __syncthreads();

    int k = blockIdx.x * blockDim.x + threadIdx.x;
    bool have = k < count;
    int k_safe = have ? k : count - 1;
    u32 p = primes[k_safe];
    u32 p0 = __shfl_sync(0xFFFFFFFFu, p, 0);
    u32 trips = (u32)(((u64)batch_span * 8) / ((u64)p0 * 30)) + 9;
    // Only the prime's own thread touches its state: this kernel writes it at the end,
    // so a switched-off thread must not read the last prime's entry here.
    u64 state = have ? nxt[k] : 0ull;
    u64 m = state & 0x7FFFFFFFFFFull;
    u64 n = (u64)p * m;
    bool ok = have && n < batch_lo + batch_span;
    u32 d = ok ? (u32)(n - batch_lo) : batch_span;
    u32 w30 = ((u32)(m %% 30) * 8) / 30;             // which wheel-30 residue m is
    u32 c7 = (u32)(m %% 7), c11 = (u32)(m %% 11), c13 = (u32)(m %% 13);
    // Multiples of 7, 11 and 13 are already cleared by the first pattern: never store them.
    for (u32 t = 0; t < trips; t++)
        if (d < batch_span) {
            u32 s = d / SPAN;                        // chunk the hit lands in
            // atomicAdd hands every thread its own slot; (4 * offset) / 15 is
            // the wheel-bit formula from the top of the file.
            if (c7 && c11 && c13) bucket[atomicAdd(&slot[s], 1u)] = (4u * (d - s * SPAN)) / 15u;
            u32 g = wgap(w30);
            d += p * g; m += g; w30 = (w30 + 1) & 7;
            c7 += g; if (c7 >= 7) c7 -= 7;
            c11 += g; if (c11 >= 11) c11 -= 11;
            c13 += g; if (c13 >= 13) c13 -= 13;
        }
    // dm = distance from m to the next multiplier coprime to 7, 11 and 13 (the one
    // bucket_count starts from). At most 4 steps.
    u32 dm = 0;
    for (u32 t = 0; t < 4u; t++)
        if (!(c7 && c11 && c13)) {
            u32 g = wgap(w30);
            dm += g; w30 = (w30 + 1) & 7;
            c7 += g; if (c7 >= 7) c7 -= 7;
            c11 += g; if (c11 >= 11) c11 -= 11;
            c13 += g; if (c13 >= 13) c13 -= 13;
        }
    // Position of m + dm in the 30030 wheel (bucket_count walks with it): one look-up per prime.
    u32 pos = ((const unsigned short *)(wheel_tab + 5760))[(u32)((m + dm) %% 30030)];
    if (ok) nxt[k] = m | ((u64)dm << 43) | ((u64)pos << 48);   // remember where to resume
}

// ============================================================================
// Medium primes
// ============================================================================

// Where does prime p start in the chunk that begins at number lo?
//
// Finds the first multiplier m >= p with p*m >= lo and returns
//   d0  = p*m - lo        (offset of that multiple inside the chunk)
//   m30 = m mod 30        (tells which multipliers after m the wheel stores)
// Returns false if p*p lies beyond this chunk: a prime only needs to cross out
// from its own square onwards, so it has nothing to do here yet.
//
//   rbk   (first number of the batch - 1) mod p, from the prep kernel
//   boff  lo minus the first number of the batch (fits in 32 bits)
//   inv   floor(2^32 / p), from the host
//   ainv  1/p mod 30, from the host
//   all   true once this chunk lies beyond the square of the largest medium
//         prime: then every prime has started and the tests on p*p are skipped
// so (rbk + boff) mod p equals (lo - 1) mod p, and mod_inv gets it with two
// multiplications: this function contains no division by p at all.
//
// m30 without dividing by p: p*m = lo + d0 and lo is a multiple of 30, so
// m = d0 / p (mod 30), which is d0 * ainv (mod 30). (d0 < p, and the host
// checks that 29 * p fits in 32 bits.)
__device__ __forceinline__ bool setup(u64 lo, bool all, u32 boff, u32 p, u32 inv, u32 ainv,
                                      u32 rbk, u32 &d0, u32 &m30) {
    if (!all) {
        u64 pp = (u64)p * p;
        if (pp >= lo + SPAN) return false;
        // p*p is inside this chunk: start there (m = p).
        if (pp >= lo) { d0 = (u32)(pp - lo); m30 = p %% 30; return true; }
    } else if (p == 0xFFFFFFFFu) return false;           // an unused slot
    // rbk + boff = lo - 1 (mod p), so this is (-lo) mod p.
    d0 = p - 1u - mod_inv(rbk + boff, p, inv);
    m30 = (d0 * ainv) %% 30;
    return true;
}

// ---- Once per batch: (first number of the batch - 1) mod p for every medium prime ----
// One thread per prime slot of the record array (see the sieve kernel); the
// value goes into the third word of the prime's 16-byte record. Unused slots
// (p = 0xFFFFFFFF) just get a value nobody reads.
extern "C" __global__ void prep(u32 *records, int count, u64 batch_lo)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
        u32 p = records[4 * k];
        records[4 * k + 2] = (u32)((batch_lo + p - 1) %% p);
    }
}

// ---- The four ways a warp crosses out the primes of one work item ----
// Lockstep rule: inside an item every loop bound is the same for all 32 lanes
// (it is derived from p0, the item's smallest prime, which needs the most
// steps). What differs per lane is only whether a step marks a bit. A lane
// with nothing to do (ok false) gets step 0 and a start position past the
// end, so it never marks anything.

// First wheel bit of run r (r = 0..7) of prime p. setup() gave d0 and m30 for
// the prime's first multiple p*m. The multiplier must advance by delta to
// reach wheel residue wres(r), so the run's first multiple is p * (m + delta),
// at offset d0 + p * delta, i.e. wheel bit (4 * offset) / 15.
__device__ __forceinline__ u32 run_start(u32 r, u32 p, u32 d0, u32 m30) {
    u32 delta = wres(r) + 30 - m30; if (delta >= 30) delta -= 30;
    return (4u * (d0 + p * delta)) / 15u;
}

// Rounds mark_run needs for the item's smallest prime p0 (inv0 = floor(2^32 / p0)):
// (SEG_BITS / (8*p0) + 1) / 4, rounded up.
__device__ __forceinline__ u32 run_rounds(u32 p0, u32 inv0) {
    return (div_inv(SEG_BITS / 8u, p0, inv0) + 4u) >> 2;
}

// Cross out one run of prime p from wheel bit j on. A run steps 8*p bits, so
// its multiples j, j + 8p, j + 16p and j + 24p each come back to the same bit
// of a word exactly p words further on: four (word, mask) pairs that move on
// by p words per round.
__device__ __forceinline__ void mark_run(u32 *bits, u32 j, u32 p, bool ok, u32 rounds) {
    u32 pw = ok ? p : 0u;
    u32 j1 = j + (p << 3), j2 = j1 + (p << 3), j3 = j2 + (p << 3);
    u32 w0 = ok ? j >> 5 : SEG_WORDS, w1 = ok ? j1 >> 5 : SEG_WORDS;
    u32 w2 = ok ? j2 >> 5 : SEG_WORDS, w3 = ok ? j3 >> 5 : SEG_WORDS;
    u32 k0 = ~(1u << (j & 31)), k1 = ~(1u << (j1 & 31));
    u32 k2 = ~(1u << (j2 & 31)), k3 = ~(1u << (j3 & 31));
    for (u32 t = 0; t < rounds; t++) {
        if (w0 < SEG_WORDS) atomicAnd(&bits[w0], k0);
        if (w1 < SEG_WORDS) atomicAnd(&bits[w1], k1);
        if (w2 < SEG_WORDS) atomicAnd(&bits[w2], k2);
        if (w3 < SEG_WORDS) atomicAnd(&bits[w3], k3);
        w0 += pw; w1 += pw; w2 += pw; w3 += pw;
    }
}

// Type 1: the whole warp on one small prime.
// The prime's multiples split into 32 "sub-runs" (8 runs x the 4 phases of
// mark_run), each of which is "this one bit, every p-th word". The sub-runs
// are taken one at a time: lane s marks words w + p*s, w + p*(s+32), ... with
// one shared mask. Since p is odd, the 32 lanes always touch 32 different words.
__device__ __forceinline__ void mark_shared(u32 *bits, u32 lane, u32 p, u32 inv,
                                            u32 d0, u32 m30, bool ok) {
    u32 trips = div_inv((SEG_WORDS - 1u) / 32u, p, inv) + 1u;   // SEG_WORDS / (32*p), rounded up
    u32 stepw = ok ? 32u * p : 0u;
    for (u32 r = 0; r < 8; r++) {
        u32 j = run_start(r, p, d0, m30);                // first bit of run r
        for (u32 c = 0; c < 4; c++, j += p << 3) {       // its 4 phases, 8*p bits apart
            u32 w = ok ? (j >> 5) + p * lane : SEG_WORDS;
            u32 mask = ~(1u << (j & 31));
            for (u32 t = 0; t < trips; t++, w += stepw)
                if (w < SEG_WORDS) atomicAnd(&bits[w], mask);
        }
    }
}

// Type 4: 32 big primes per warp, each with only a handful of multiples in the
// chunk. Setting up 8 mostly empty runs would cost more than the marking, so
// the lane walks its prime's multiples in increasing order instead, like the
// bucket kernels. WALK_TAB[m30] gives the distance from m30 up to the first
// wheel residue (low 3 bits) and where the list of gaps must start for it.
// trips = most stored multiples the item's smallest prime has in a chunk.
__device__ __forceinline__ void mark_walk(u32 *bits, u32 p, u32 d0, u32 m30, bool ok, u32 trips) {
    u32 e = WALK_TAB[m30];
    u32 d = ok ? d0 + p * (e & 7u) : SPAN;               // offset of the first stored multiple
    // The 8 wheel gaps in one register, the next one in the low 4 bits.
    u32 gaps = __funnelshift_r(GAPS, GAPS, e >> 3);
    for (u32 t = 0; t < trips; t++)
        if (d < SPAN) {
            u32 j = (4u * d) / 15u;
            atomicAnd(&bits[j >> 5], ~(1u << (j & 31)));
            d += p * (gaps & 15u);
            gaps = __funnelshift_r(gaps, gaps, 4u);      // rotate to the next gap
        }
}

// ---- Pre-sieve: stamp the repeating patterns of the smallest primes ----
// Pattern g repeats every `period` bits, so chunk bit i equals pattern bit
// (first_bit + i) mod period. Each chunk word is cut out of the pattern at a
// bit offset x: __funnelshift_r glues two neighbouring pattern words together
// and shifts right by x mod 32. The first group initialises the chunk; later
// groups AND into it. (The table has 64 spare bits past the period, so
// reading the word after the last one is safe.)
// Thread t takes words t, t + threads, t + 2 * threads, ... so the 32 lanes
// of a warp read 32 neighbouring pattern words: one cache line instead of 32
// scattered ones.
//
// The chunk's own offset, first_bit mod period, needs a 64-bit division
// (several hundred cycles). It is the same for every thread, so one thread
// per group works it out and shares it in first_x[]; everyone else only adds
// their own 32 * thread index and reduces with mod_inv.
__device__ __forceinline__ void stamp_patterns(u32 *bits, u32 *first_x, const u32 *pat,
                                               const u32 *meta, int ng, u64 first_bit,
                                               u32 threads) {
    if (threadIdx.x < (u32)ng)
        first_x[threadIdx.x] = (u32)(first_bit %% meta[4 * threadIdx.x + 1]);
    __syncthreads();
    for (int g = 0; g < ng; g++) {
        const u32 *pattern = pat + meta[4 * g];
        const u32 period = meta[4 * g + 1];
        const u32 advance = meta[4 * g + 3];              // pattern offset gained per loop step
        u32 x = mod_inv(first_x[g] + 32u * threadIdx.x, period, meta[4 * g + 2]);
        u32 w = threadIdx.x;
        // Four words per step: the eight loads are issued before any is used.
        for (; w + 3u * threads < SEG_WORDS; w += 4u * threads) {
            u32 x0 = x;
            u32 x1 = x0 + advance; if (x1 >= period) x1 -= period;
            u32 x2 = x1 + advance; if (x2 >= period) x2 -= period;
            u32 x3 = x2 + advance; if (x3 >= period) x3 -= period;
            u32 a0 = pattern[x0 >> 5], b0 = pattern[(x0 >> 5) + 1];
            u32 a1 = pattern[x1 >> 5], b1 = pattern[(x1 >> 5) + 1];
            u32 a2 = pattern[x2 >> 5], b2 = pattern[(x2 >> 5) + 1];
            u32 a3 = pattern[x3 >> 5], b3 = pattern[(x3 >> 5) + 1];
            if (g == 0) {
                bits[w + 0u * threads] = __funnelshift_r(a0, b0, x0 & 31);
                bits[w + 1u * threads] = __funnelshift_r(a1, b1, x1 & 31);
                bits[w + 2u * threads] = __funnelshift_r(a2, b2, x2 & 31);
                bits[w + 3u * threads] = __funnelshift_r(a3, b3, x3 & 31);
            } else {
                bits[w + 0u * threads] &= __funnelshift_r(a0, b0, x0 & 31);
                bits[w + 1u * threads] &= __funnelshift_r(a1, b1, x1 & 31);
                bits[w + 2u * threads] &= __funnelshift_r(a2, b2, x2 & 31);
                bits[w + 3u * threads] &= __funnelshift_r(a3, b3, x3 & 31);
            }
            x = x3 + advance; if (x >= period) x -= period;
        }
        for (; w < SEG_WORDS; w += threads) {
            u32 v = __funnelshift_r(pattern[x >> 5], pattern[(x >> 5) + 1], x & 31);
            if (g == 0) bits[w] = v; else bits[w] &= v;
            x += advance; if (x >= period) x -= period;
        }
    }
}

// ---- Large primes: clear every bit listed in this chunk's bucket ----
// The bucket is the range [begin, end) of `bucket`; thread t takes entries
// t, t + threads, ... Two threads may hit the same word, hence atomicAnd.
__device__ __forceinline__ void apply_bucket(u32 *bits, const u32 *bucket, u32 begin, u32 end,
                                             u32 threads) {
    u32 i = begin + threadIdx.x;
    for (; i + 3u * threads < end; i += 4u * threads) {
        u32 j0 = bucket[i + 0u * threads], j1 = bucket[i + 1u * threads];
        u32 j2 = bucket[i + 2u * threads], j3 = bucket[i + 3u * threads];
        atomicAnd(&bits[j0 >> 5], ~(1u << (j0 & 31)));
        atomicAnd(&bits[j1 >> 5], ~(1u << (j1 & 31)));
        atomicAnd(&bits[j2 >> 5], ~(1u << (j2 & 31)));
        atomicAnd(&bits[j3 >> 5], ~(1u << (j3 & 31)));
    }
    for (; i < end; i += threads) {
        u32 j = bucket[i];
        atomicAnd(&bits[j >> 5], ~(1u << (j & 31)));
    }
}

// ---- Count this thread's share of the bits still set: those numbers are prime ----
// Only the first `valid` bits of the chunk count (the rest stand for numbers
// at or above N); in the very first chunk, bit 0 is the number 1.
__device__ __forceinline__ u32 count_survivors(const u32 *bits, u32 valid, bool first_chunk,
                                               u32 threads) {
    u32 local = 0;
    for (u32 w = threadIdx.x; w * 32 < valid; w += threads) {
        u32 v = bits[w];
        if (w == 0 && first_chunk) v &= ~1u;       // the number 1 is not prime
        u32 r = valid - w * 32;
        if (r < 32) v &= (1u << r) - 1;            // last word: drop the bits at or above N
        local += __popc(v);                        // number of set bits
    }
    return local;
}

// ============================================================================
// The sieve itself: one block = one chunk of SEG_BITS wheel bits (SPAN numbers)
//
//   records         one 16-byte record per medium-prime slot, laid out item by
//                   item: p, floor(2^32 / p), the prep value (written by the
//                   prep kernel for every batch) and 1/p mod 30
//   items, n_items  work-item table: items[row * warps + warp]
//   pat, meta, ng   pre-sieve patterns; meta = (first word, period in bits,
//                   floor(2^32 / period), (32 * threads) mod period) per group
//   bucket, seg_start, use_b   this batch's buckets and where each chunk's begins
//   first_seg       index of the batch's first chunk
//   g_end           wheel bits that belong to numbers below N (global count)
//   all_from        square of the largest medium prime
//   out             grand total of primes found, added to by every block
// ============================================================================
extern "C" __global__ void sieve(const u32 *records, const u32 *items, int n_items,
                                 const u32 *pat, const u32 *meta, int ng,
                                 const u32 *bucket, const u32 *seg_start, int use_b,
                                 u64 first_seg, u64 g_end, u64 all_from,
                                 unsigned long long *out)
{
    extern __shared__ u32 bits[];               // the chunk: SEG_WORDS words, 1 bit = "maybe prime"
    __shared__ u32 block_count;                 // survivors counted by this block
    __shared__ u32 pat_x0[8];                   // per pattern group: where this chunk starts in it

    u64 seg = first_seg + blockIdx.x;           // which chunk this block is
    u64 first_bit = seg * (u64)SEG_BITS;        // global index of the chunk's first wheel bit
    if (first_bit >= g_end) return;             // the chunk lies entirely at or above N
    u64 lo = seg * (u64)SPAN;                   // first number of this chunk (a multiple of 30)
    const u32 threads = blockDim.x;

    // ---- a) Pre-sieve patterns ----
    stamp_patterns(bits, pat_x0, pat, meta, ng, first_bit, threads);
    if (threadIdx.x == 0) block_count = 0;
    __syncthreads();                            // the chunk is initialised before bits are cleared

    // ---- b) Large primes ----
    if (use_b)
        apply_bucket(bits, bucket, seg_start[blockIdx.x], seg_start[blockIdx.x + 1], threads);
    __syncthreads();

    // ---- c) Medium primes ----
    // Each warp works through its own column of the work-item table. The host
    // built the columns so that all warps have about the same amount of work,
    // and warps never wait for each other. An item is (type << 28) | (trip
    // count of a walk item << 18) | index of its first prime slot.
    const u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, warps = threads >> 5;
    const u32 boff = blockIdx.x * (u32)SPAN;    // this chunk's start, relative to the batch
    const bool all = lo >= all_from;            // every medium prime's square lies below this chunk
    u32 next_desc = n_items > 0 ? items[warp] : 0u;     // read one item ahead
    for (int it = 0; it < n_items; it++) {
        u32 desc = next_desc;
        u32 type = desc >> 28, idx = desc & 0x3FFFFu, walk_trips = (desc >> 18) & 0x3FFu;
        if (type == ITEM_END) break;            // this warp's column is finished
        next_desc = it + 1 < n_items ? items[(u32)(it + 1) * warps + warp] : 0u;

        // Which prime of the item this lane works on: the one shared prime,
        // one of 4 (8 lanes each), or one of 32 (a prime per lane).
        u32 k = idx + (type == ITEM_SHARED ? 0u : (type == ITEM_QUAD ? lane >> 3 : lane));
        uint4 rec = ((const uint4 *)records)[k];
        u32 p = rec.x, inv = rec.y, rbk = rec.z, ainv = rec.w;
        u32 p0 = __shfl_sync(0xFFFFFFFFu, p, 0);           // smallest prime of the item (lane 0)
        if (!all && (u64)p0 * p0 >= lo + SPAN) continue;   // none of the item's primes has started
        u32 d0 = 0, m30 = 0;
        bool ok = setup(lo, all, boff, p, inv, ainv, rbk, d0, m30);   // false: nothing to do
        u32 inv0 = __shfl_sync(0xFFFFFFFFu, inv, 0);       // reciprocal of the smallest prime

        if (type == ITEM_SHARED) {
            mark_shared(bits, lane, p, inv, d0, m30, ok);
        } else if (type == ITEM_QUAD) {
            // Type 2: four primes per warp. A lane takes one run (lane & 7) of
            // one prime (lane >> 3).
            mark_run(bits, run_start(lane & 7, p, d0, m30), p, ok, run_rounds(p0, inv0));
        } else if (type == ITEM_RUNS) {
            // Type 3: 32 primes per warp. A lane takes one prime and does all 8
            // of its runs, one after another.
            u32 rounds = run_rounds(p0, inv0);
            for (u32 r = 0; r < 8; r++) mark_run(bits, run_start(r, p, d0, m30), p, ok, rounds);
        } else {
            // Type 4 (ITEM_WALK). The trip count comes from the host, or is
            // worked out here when it was too large for the table entry.
            u32 trips = walk_trips;
            if (!walk_trips) trips = ((div_inv(SPAN, p0, inv0) + 1u) * 8u) / 30u + 2u;
            mark_walk(bits, p, d0, m30, ok, trips);
        }
    }
    __syncthreads();                            // all crossing-out is finished before counting

    // ---- d) Count ----
    // "valid" is how many of this chunk's bits stand for numbers below N (all
    // of them, except in the last chunk).
    u64 left = g_end - first_bit;
    u32 valid = left < SEG_BITS ? (u32)left : SEG_BITS;
    u32 local = count_survivors(bits, valid, first_bit == 0, threads);
    // Add up the 32 lanes of each warp (lane 0 ends up with the warp's sum),
    // then the warps of the block, then add the block's total to the answer.
    for (int s = 16; s > 0; s >>= 1) local += __shfl_down_sync(0xFFFFFFFFu, local, s);
    if ((threadIdx.x & 31) == 0) atomicAdd(&block_count, local);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(out, (unsigned long long)block_count);
}
"""


def check(code, what):
    """Raise if a CUDA or NVRTC call returned a non-zero error code."""
    if code != 0:
        raise RuntimeError(f"{what} failed with error {code}")


class SettingsError(ValueError):
    """A chunk size, thread count or setting that this program cannot run."""


class Gpu:
    """The compiled kernels for one chunk size, plus what is needed to launch them.

    Compiling takes about a third of a second, so create one Gpu and reuse it
    for many count_primes() calls. close() unloads the kernels from the GPU
    again; `with Gpu(...) as gpu:` does that automatically, and so does dropping
    the last reference to the object.

    Attributes:
        seg_words, seg_bits, span: chunk size in words, wheel bits and numbers.
        threads: threads per chunk.
        shmem: bytes of shared memory one chunk needs.
        sieve, prep, bucket_count, bucket_scan, bucket_scatter: kernel handles.
    """

    def __init__(self, seg_words=SEG_WORDS, threads=THREADS, kernel=None):
        """Compile the kernels.

        Args:
            seg_words: 32-bit words per chunk (at least 1; the chunk must fit in
                the shared memory of one block).
            threads: threads per chunk (a multiple of 32, from 32 to 1024).
            kernel: alternative kernel source, used by experiments; None means KERNEL.

        Raises:
            SettingsError (a ValueError): the chunk size or thread count is not usable.
        """
        seg_words, threads = operator.index(seg_words), operator.index(threads)
        if threads % 32 or not 32 <= threads <= 1024:
            raise SettingsError(f"threads must be a multiple of 32 from 32 to 1024, got {threads}")
        if seg_words < 1:
            raise SettingsError(f"seg_words must be at least 1, got {seg_words}")
        # The kernels hold a chunk's span in a 32-bit int and compute 4 * (offset in the chunk).
        if seg_words * 120 >= 2**30:
            raise SettingsError(f"seg_words must be at most {(2**30 - 1) // 120}, got {seg_words}")
        self.seg_words, self.seg_bits, self.threads = seg_words, seg_words * 32, threads
        self.span = self.seg_bits // 8 * 30
        # Fill the chunk size into the source text; this also turns %% into %.
        source = (kernel or KERNEL) % {"SEG_WORDS": seg_words, "MAX_BATCH": MAX_BATCH}

        # --- Compile with NVRTC, the runtime compiler bundled with PyTorch ---
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        os.add_dll_directory(torch_lib)
        nvrtc = ctypes.WinDLL(os.path.join(torch_lib, NVRTC_DLL))
        major, minor = torch.cuda.get_device_capability()      # e.g. (8, 6) for an RTX 30-series
        prog = ctypes.c_void_p()
        check(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"gpu_sieve5.cu",
                                       0, None, None), "nvrtcCreateProgram")
        try:
            opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{major}{minor}".encode())
            if nvrtc.nvrtcCompileProgram(prog, 1, opts) != 0:
                # Show the compiler's own error messages instead of a bare error code.
                size = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
                log = ctypes.create_string_buffer(size.value)
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError(log.value.decode())
            # The result is a "cubin": machine code for this GPU.
            size = ctypes.c_size_t()
            check(nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size)), "nvrtcGetCUBINSize")
            cubin = ctypes.create_string_buffer(size.value)
            check(nvrtc.nvrtcGetCUBIN(prog, cubin), "nvrtcGetCUBIN")
        finally:
            # The compiler's own copy is not needed once the machine code is copied out
            # (or the compilation has failed).
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        # --- Load it through the CUDA driver API and look up each kernel ---
        self.cuda = ctypes.WinDLL(CUDA_DLL)
        torch.zeros(1, device="cuda")  # let PyTorch create the CUDA context we load into
        module = ctypes.c_void_p()
        check(self.cuda.cuModuleLoadData(ctypes.byref(module), cubin), "cuModuleLoadData")
        self._module = module              # owned from here on; close() unloads it
        try:
            for name in ("sieve", "prep", "bucket_count", "bucket_scan", "bucket_scatter"):
                f = ctypes.c_void_p()
                check(self.cuda.cuModuleGetFunction(ctypes.byref(f), module, name.encode()), name)
                setattr(self, name, f)

            # The chunk lives in dynamic shared memory; sizes above 48 KB need this opt-in.
            self.shmem = seg_words * 4
            max_dynamic_shared_size = 8    # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            code = self.cuda.cuFuncSetAttribute(self.sieve, max_dynamic_shared_size, self.shmem)
            if code != 0:
                raise SettingsError(
                    f"a chunk of {seg_words} words needs {self.shmem} bytes of shared memory, "
                    f"which this GPU does not give one block (cuFuncSetAttribute error {code})")
        except BaseException:
            self.close()                   # do not leave a half-built Gpu's kernels on the GPU
            raise

    def close(self):
        """Unload the kernels from the GPU. Harmless to call twice.

        The Gpu cannot launch anything afterwards. Waits first for everything
        already queued, so nothing of ours is still running when the code goes.
        """
        module, self._module = getattr(self, "_module", None), None
        if module is not None:
            torch.cuda.synchronize()
            check(self.cuda.cuModuleUnload(module), "cuModuleUnload")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        # For a Gpu that is dropped without close(). When Python itself is shutting
        # down the driver frees everything anyway, and calling into it is not safe.
        if not sys.is_finalizing():
            try:
                self.close()
            except Exception:
                pass

    def params(self, args):
        """Pack kernel arguments the way cuLaunchKernel wants them.

        The driver takes an array of pointers, one to each argument value.
        Returns (pointer array, the argument objects). Keep the returned tuple
        alive for as long as it is used: if Python freed the argument objects,
        the pointers would dangle and the kernel would read garbage.
        """
        arr = (ctypes.c_void_p * len(args))(
            *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        return arr, list(args)

    def launch(self, func, blocks, threads, params, shmem=0):
        """Queue one kernel: `blocks` blocks of `threads` threads each.

        Returns at once; the GPU runs launches in the order they were queued.
        """
        if self._module is None:
            raise RuntimeError("this Gpu has been closed")
        code = self.cuda.cuLaunchKernel(func, blocks, 1, 1, threads, 1, 1, shmem, None,
                                        params[0], None)
        check(code, "cuLaunchKernel")


def primes_upto(limit):
    """Return all primes <= limit as a numpy array (plain sieve on the CPU).

    Only needed up to sqrt(N), so it is tiny next to the GPU's work.
    """
    s = np.ones(limit + 1, dtype=bool)
    s[:2] = False
    for i in range(2, math.isqrt(limit) + 1):
        if s[i]:
            s[i * i :: i] = False
    return np.nonzero(s)[0]


def presieve_patterns(groups, threads):
    """Build one repeating wheel-bit pattern per group of small primes.

    For a group (a, b, c) the pattern says, for every wheel bit, "not divisible
    by a, b or c". It repeats every q = a*b*c blocks of 30 numbers, i.e. every
    8*q bits. All patterns are packed into one buffer of 32-bit words.

    Args:
        groups: the prime groups to build patterns for.
        threads: threads per chunk; thread t stamps words t, t + threads, ...

    Returns:
        (words, meta): meta holds four numbers per group: index of the first
        word, period P in bits, floor(2^32 / P) for the kernel's mod_inv, and
        how far the pattern offset moves per stamping step, (32 * threads) mod P.
    """
    wheel = np.array(WHEEL, dtype=np.int64)
    parts, meta, at = [], [], 0
    for group in groups:
        q = int(np.prod(group))
        # n[block, residue] = the number that wheel bit stands for. 8 extra
        # blocks (64 bits) past the period let the kernel read one word beyond
        # the end without a special case.
        n = 30 * np.arange(q + 8, dtype=np.int64)[:, None] + wheel[None, :]
        keep = np.ones(n.shape, dtype=bool)
        for p in group:
            keep &= (n % p) != 0
        bits = keep.reshape(-1)                       # bit 8*block + residue index
        pad = np.ones((-len(bits)) % 32, dtype=bool)  # up to a whole number of words
        words = np.packbits(np.concatenate([bits, pad]), bitorder="little").view(np.uint32)
        parts.append(words)
        meta += [at, 8 * q, (1 << 32) // (8 * q), (32 * threads) % (8 * q)]
        at += len(words)
    return np.concatenate(parts), np.array(meta, dtype=np.uint32)


def build_items(med, seg_bits, span, warps, t1, t2, walk):
    """Pack the medium primes into work items and deal them out evenly to the warps.

    A work item is what one warp does in one go. Its type depends on the size
    of its first prime, because small primes have many multiples per chunk and
    big ones only a few:

        type 1 (p < t1)        1 prime, shared by all 32 threads of the warp
        type 2 (p < t2)        4 primes, each thread does one of a prime's 8 runs
        type 3 (p < walk)      32 primes, each thread does all 8 runs of its prime
        type 4 (otherwise)     32 primes, each thread walks its prime's multiples

    Each item gets a rough cost (instructions the warp will execute). Items are
    then handed out heaviest first, always to the warp with the least work so
    far, so that all warps finish at about the same time.

    Args:
        med: medium primes, ascending.
        seg_bits, span: chunk size in wheel bits and in numbers.
        warps: warps per chunk (threads / 32).
        t1, t2, walk: the thresholds above.

    Returns:
        (layout, table, n_items)
        layout: the primes item by item; unused slots hold NO_PRIME.
        table: flattened [n_items x warps] array; entry = (type << 28) |
            (trip count of a walk item << 18) | index of the item's first
            prime in layout; 0 (ITEM_END) = no more items.
        n_items: rows in the table.
    """
    todo, i, at = [], 0, 0
    layout = []
    while i < len(med):
        p = int(med[i])
        # cost = fixed set-up + (loop steps) * (instructions per step); see the kernel.
        if p < t1:
            typ, size, cost = ITEM_SHARED, 1, 80 + 32 * (8 + 4 * (seg_bits // (1024 * p) + 1))
        elif p < t2:
            typ, size, cost = ITEM_QUAD, 4, 80 + 8 * (seg_bits // (8 * p) + 1)
        elif p < walk:
            typ, size, cost = ITEM_RUNS, 32, 130 + 64 * (seg_bits // (8 * p) + 1)
        else:
            typ, size, cost = ITEM_WALK, 32, 90 + 12 * (((span // p + 1) * 8) // 30 + 2)
        part = [int(q) for q in med[i:i + size]]
        layout += part + [NO_PRIME] * (size - len(part))     # the last item may be short
        # The walk loop's trip count rides in the table entry when it fits in 10 bits.
        trips = ((span // p + 1) * 8) // 30 + 2 if typ == ITEM_WALK else 0
        todo.append((cost, (typ << 28) | ((trips if trips < 1024 else 0) << 18) | at))
        at += size
        i += size

    # Greedy balancing with a min-heap of (work so far, warp).
    if at > 2**18:
        raise SettingsError("too many medium primes for the work-item table; use a smaller --large")
    todo.sort(reverse=True)
    heap = [(0, w) for w in range(warps)]
    cols = [[] for _ in range(warps)]
    for cost, desc in todo:
        load, w = heapq.heappop(heap)
        cols[w].append(desc)
        heapq.heappush(heap, (load + cost, w))

    # One column per warp, padded with zeros (ITEM_END) to the longest column.
    n_items = max((len(c) for c in cols), default=0)
    table = np.zeros((max(1, n_items), warps), dtype=np.uint32)
    for w, c in enumerate(cols):
        table[:len(c), w] = c
    return np.array(layout or [NO_PRIME], dtype=np.uint32), table.reshape(-1), n_items


def dev_u32(a):
    """Copy an array to the GPU as unsigned 32-bit values.

    PyTorch has no unsigned 32-bit type, so the same bytes are sent as int32;
    the kernels read them as unsigned.
    """
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.uint32).view(np.int32)).cuda()


def dev_u64(a):
    """Copy an array to the GPU as unsigned 64-bit values (sent as int64 bytes)."""
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.uint64).view(np.int64)).cuda()


def dev_empty(count):
    """An uninitialised GPU buffer of `count` 32-bit words."""
    return torch.empty(count, dtype=torch.int32, device="cuda")


def _medium_tables(med, seg_bits, span, threads, t1, t2, walk):
    """Put the medium primes' work items and per-prime records on the GPU.

    Returns a namespace with the GPU buffers (records, items) and n_items,
    n_slots (prime slots, used or not) and all_from (the square of the largest
    medium prime).
    """
    layout, table, n_items = build_items(med, seg_bits, span, threads // 32, t1, t2, walk)
    # The sieve kernel computes 4 * (d0 + p * delta) in 32 bits, where d0 < max(span, p)
    # and delta <= 29.
    if len(med) and 4 * (max(span, int(med[-1])) + 29 * int(med[-1])) >= 2**32:
        raise SettingsError("medium primes too large for 32-bit offsets; use a smaller --large")
    # One 16-byte record per prime slot, for the kernel's div_inv / mod_inv and for setup():
    # p, floor(2^32 / p), a word that prep fills in for every batch, and 1/p mod 30
    # (1/p = p^3 mod 30, as p^4 = 1). An unused slot holds values nobody uses.
    slots = layout.astype(np.uint64)
    records = np.zeros((len(layout), 4), dtype=np.uint32)
    records[:, 0], records[:, 1], records[:, 3] = layout, (1 << 32) // slots, (slots % 30) ** 3 % 30
    return SimpleNamespace(
        records=dev_u32(records.reshape(-1)), items=dev_u32(table),
        n_items=n_items, n_slots=len(layout),
        all_from=int(med[-1]) ** 2 if len(med) else 0)


def _plan_batches(n, seg_bits, span, big, batch):
    """Return (g_end, n_segs, batch): wheel bits below n, chunks needed, chunks per batch."""
    # Wheel bits for numbers below n: 8 per full block of 30, plus the residues below n % 30.
    g_end = 8 * (n // 30) + sum(1 for w in WHEEL if w < n % 30)
    n_segs = max(1, -(-g_end // seg_bits))                   # chunks needed (rounded up)
    batch = max(1, min(batch, MAX_BATCH, n_segs))
    # Keep the bucket buffer (4 bytes per hit, see max_hits in _bucket_tables)
    # within MAX_BUCKET_BYTES by halving the batch. Only unusual settings get here.
    # Per batch: the hits of `batch` chunks, plus 8 spare slots per prime.
    hits_per_chunk = float(np.sum(span * 8 / (30.0 * big)))
    while batch > 1 and 4 * (hits_per_chunk * batch + 8 * len(big)) > MAX_BUCKET_BYTES:
        batch = (batch + 1) // 2
    return g_end, n_segs, batch


def _bucket_tables(gpu, big, n, batch, batch_lo, bucket_threads):
    """Allocate the bucket kernels' buffers and pack their arguments.

    Args:
        big: the large primes, ascending (at least one).
        batch_lo: the ctypes value holding the current batch's first number;
            the caller updates it in place before every batch.

    Returns a namespace: threads and blocks (launch shape of bucket_count and
    bucket_scatter), count, scan and scatter (packed arguments of the three
    kernels), bucket and seg_start (read by the sieve kernel), and buffers
    (everything else the kernels point into, kept alive here).
    """
    batch_span = batch * gpu.span
    # The bucket kernels keep offsets inside a batch in 32 bits, and one
    # step moves a prime's offset by at most 22*p (22 is the largest gap
    # between multipliers coprime to 30030).
    if batch_span + 22 * int(big[-1]) >= 2**32:
        raise SettingsError("batch too large for 32-bit offsets; use a smaller --batch")
    # nxt keeps a multiplier in 43 bits. The bucket kernels always walk a whole
    # batch_span, so the largest one stored is the first one past the end of the
    # last batch, which is below n + batch_span (dm has its own field).
    if (n + batch_span) // int(big[0]) + 64 >= 2**43:
        raise SettingsError(
            "--large is too small for this N: a multiplier would not fit in 43 bits")
    threads = min(gpu.threads, bucket_threads)
    blocks = -(-len(big) // threads)                         # blocks of large primes
    primes = dev_u32(big)
    # The bucket walk visits only multipliers coprime to 30030 = 2*3*5*7*11*13 (the rest are
    # cleared by the wheel and the first pattern): `residues`, at wheel positions `position`.
    residues = np.array([r for r in range(30030) if math.gcd(r, 30030) == 1], dtype=np.int64)
    position = np.zeros(30030, dtype=np.uint64)
    position[residues] = np.arange(len(residues), dtype=np.uint64)
    # One buffer: the 5,760 one-byte gaps, then each residue's wheel position (16 bits).
    gaps = np.diff(np.append(residues, residues[0] + 30030)).astype(np.uint8)
    table = np.concatenate([gaps, position.astype(np.uint16).view(np.uint8)])
    wheel_tab = torch.from_numpy(table.view(np.int8)).cuda()
    # Each large prime starts at multiplier m = p (at p*p); its wheel position sits in
    # the top 16 bits.
    nxt = dev_u64(big.astype(np.uint64) | (position[big % 30030] << np.uint64(48)))
    # Room for the most hits one batch can produce (an upper bound; the
    # exact layout comes from bucket_count and bucket_scan).
    max_hits = int(np.sum(batch_span * 8 // (30 * big) + 8))
    bucket = dev_empty(max_hits)
    cnt = dev_empty(blocks * batch)
    offs = dev_empty(blocks * batch)
    seg_start = dev_empty(batch + 1)

    def ptr(t):
        return ctypes.c_void_p(t.data_ptr())

    n_primes, chunks = ctypes.c_int(len(big)), ctypes.c_int(batch)
    span32 = ctypes.c_uint(batch_span)
    return SimpleNamespace(
        threads=threads, blocks=blocks, bucket=bucket, seg_start=seg_start,
        count=gpu.params([ptr(primes), n_primes, ptr(nxt), batch_lo, span32, chunks,
                          ptr(cnt), ptr(wheel_tab)]),
        scan=gpu.params([ptr(cnt), ctypes.c_int(blocks), chunks, ptr(offs), ptr(seg_start)]),
        scatter=gpu.params([ptr(primes), n_primes, ptr(nxt), batch_lo, span32, chunks,
                            ptr(seg_start), ptr(offs), ptr(bucket), ptr(wheel_tab)]),
        buffers=(primes, nxt, wheel_tab, cnt, offs))


def count_primes(gpu, n, batch=MAX_BATCH, large=None, groups=DEFAULT_GROUPS,
                 t1=None, t2=None, walk=None, bucket_threads=BUCKET_THREADS):
    """Count the primes below n (n itself is not included).

    Args:
        gpu: a Gpu (compiled kernels for one chunk size).
        n: upper bound.
        batch: chunks per round of kernel launches (at most MAX_BATCH).
        large: primes >= this go through buckets. Default: 7/8 of the number
            of wheel bits in a chunk, i.e. primes that hit a chunk about once
            or less.
        groups: how many pre-sieve pattern groups to use (1-8).
        t1, t2, walk: work-item thresholds, see build_items.
        bucket_threads: threads per block in the bucket kernels.

    Returns:
        The number of primes below n. Every setting gives the same answer;
        they only change the speed.

    Raises:
        TypeError: n or a setting is not an integer (a float is refused, not rounded).
        ValueError: n is negative or above MAX_N.
        SettingsError (a ValueError): the settings ask for
            something the 32-bit offsets or the tables cannot hold (the message
            says which setting to change).
    """
    n = operator.index(n)
    if n < 0 or n > MAX_N:
        raise ValueError(f"n must be between 0 and {MAX_N}, got {n}")
    bucket_threads = operator.index(bucket_threads)
    if bucket_threads % 32 or not 32 <= bucket_threads <= 1024:
        raise SettingsError(
            f"bucket_threads must be a multiple of 32 from 32 to 1024, got {bucket_threads}")
    # The other settings must be whole numbers too. A float is refused, not rounded: NaN, for
    # one, compares false with every prime and would drop primes from both classes below.
    batch, groups = operator.index(batch), operator.index(groups)
    large, t1, t2, walk = (v if v is None else operator.index(v) for v in (large, t1, t2, walk))
    if n <= 2:
        return 0
    seg_bits, span, threads = gpu.seg_bits, gpu.span, gpu.threads
    large = seg_bits * 7 // 8 if large is None else large
    t1 = T1 if t1 is None else t1
    t2 = T2 if t2 is None else t2
    walk = WALK if walk is None else walk

    # --- Split the sieving primes (all primes up to sqrt(n)) into classes ---
    use_groups = GROUPS[:max(1, min(groups, len(GROUPS)))]
    pre = np.array([p for g in use_groups for p in g])      # handled by the patterns
    base = primes_upto(math.isqrt(n))
    base = base[base > pre.max()]                            # 2, 3, 5 and pattern primes are done
    med = base[base < large]                                 # crossed out inside each chunk
    big = base[base >= large]                                # delivered through buckets

    # --- Data that stays on the GPU for the whole run ---
    pat_words, meta_arr = presieve_patterns(use_groups, threads)
    pat, meta = dev_u32(pat_words), dev_u32(meta_arr)
    medium = _medium_tables(med, seg_bits, span, threads, t1, t2, walk)
    out = torch.zeros(1, dtype=torch.int64, device="cuda")   # the running total

    g_end, n_segs, batch = _plan_batches(n, seg_bits, span, big, batch)
    # These two are passed to the kernels by reference and updated in place for each batch.
    first_seg = ctypes.c_ulonglong(0)
    batch_lo = ctypes.c_ulonglong(0)
    if len(big):
        buckets = _bucket_tables(gpu, big, n, batch, batch_lo, bucket_threads)
        bucket, seg_start = buckets.bucket, buckets.seg_start
    else:
        # No large primes: the sieve kernel still needs valid pointers, but never reads them.
        buckets = None
        bucket = seg_start = torch.zeros(1, dtype=torch.int32, device="cuda")

    # setup() adds (batch start mod p) to a chunk's offset in the batch, in 32 bits.
    if batch * span + (int(med[-1]) if len(med) else 0) >= 2**32:
        raise SettingsError("batch too large for 32-bit offsets; use a smaller --batch")

    def ptr(t):
        return ctypes.c_void_p(t.data_ptr())

    p_prep = gpu.params([ptr(medium.records), ctypes.c_int(medium.n_slots), batch_lo])
    p_sieve = gpu.params([ptr(medium.records), ptr(medium.items), ctypes.c_int(medium.n_items),
                          ptr(pat), ptr(meta), ctypes.c_int(len(use_groups)),
                          ptr(bucket), ptr(seg_start), ctypes.c_int(buckets is not None),
                          first_seg, ctypes.c_ulonglong(g_end), ctypes.c_ulonglong(medium.all_from),
                          ptr(out)])

    # --- The main loop: one round of kernels per batch of chunks ---
    # Launches only queue work; the GPU runs them in order, so each kernel sees
    # the results of the ones before it. Batches also keep every single launch
    # short, which Windows requires (it resets a GPU that is busy for ~2 s).
    for start in range(0, n_segs, batch):
        first_seg.value = start
        batch_lo.value = start * span
        if medium.n_items:
            gpu.launch(gpu.prep, -(-medium.n_slots // PREP_THREADS), PREP_THREADS, p_prep)
        if buckets:
            gpu.launch(gpu.bucket_count, buckets.blocks, buckets.threads, buckets.count)
            gpu.launch(gpu.bucket_scan, 1, batch, buckets.scan)
            gpu.launch(gpu.bucket_scatter, buckets.blocks, buckets.threads, buckets.scatter)
        gpu.launch(gpu.sieve, min(batch, n_segs - start), threads, p_sieve, gpu.shmem)
    torch.cuda.synchronize()                                 # wait for the GPU to finish everything
    total = int(out.item())

    # PyTorch keeps freed GPU buffers for reuse. Drop this run's buffers and,
    # if the pile has grown large, give it back to the driver (see MAX_CACHED_BYTES).
    del buckets, bucket, seg_start, medium, pat, meta, out, p_prep, p_sieve
    if torch.cuda.memory_reserved() > MAX_CACHED_BYTES:
        torch.cuda.empty_cache()

    # The wheel never stores 2, 3, 5, and the patterns cross out their own primes: add those back.
    return total + sum(1 for p in (2, 3, 5) if p < n) + int(np.count_nonzero(pre < n))


def parse_limit(text):
    """Turn the bound given on the command line into an exact integer.

    Accepts plain digits (1000000) and scientific notation that names a whole
    number (1e6, 2.5e9). The value is never passed through a float, so every
    digit of a long bound counts. Anything else is refused: negative numbers,
    fractions, text, and bounds above MAX_N.
    """
    if not re.fullmatch(r"\+?[0-9]+(\.[0-9]+)?([eE]\+?[0-9]+)?", text):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a whole number; write it like 1000000 or 1e6")
    try:
        d = decimal.Decimal(text)
    except decimal.InvalidOperation:
        raise argparse.ArgumentTypeError(f"{text!r} is out of range") from None
    if d > MAX_N:
        raise argparse.ArgumentTypeError(f"N must be at most {MAX_N}")
    if d != d.to_integral_value():
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number")
    return int(d)


def main():
    """Command-line entry point: parse the arguments, count, print the result and the time."""
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=parse_limit, default=10**9,
                    help="count primes below N; N itself is not counted "
                         "(digits or 1e12 style, at most 10^15)")
    ap.add_argument("--batch", type=int, default=MAX_BATCH,
                    help=f"chunks per batch (max {MAX_BATCH})")
    ap.add_argument("--large", type=int, default=None,
                    help="primes >= this use buckets (default: 7/8 of the chunk bits)")
    ap.add_argument("--groups", type=int, default=DEFAULT_GROUPS,
                    help="pre-sieve pattern groups (1-8)")
    ap.add_argument("--t1", type=int, default=T1, help="primes below this: one prime per warp")
    ap.add_argument("--t2", type=int, default=T2, help="primes below this: four primes per warp")
    ap.add_argument("--walk", type=int, default=WALK,
                    help="primes from here: walk multiples in order")
    ap.add_argument("--seg-words", type=int, default=SEG_WORDS, help="32-bit words per chunk")
    ap.add_argument("--threads", type=int, default=THREADS, help="threads per chunk")
    a = ap.parse_args()
    n = a.n

    t0 = time.perf_counter()
    with Gpu(a.seg_words, a.threads) as gpu:
        compile_secs = time.perf_counter() - t0
        # A small run first, so one-off start-up costs are not counted in the timing.
        count_primes(gpu, 10**7, a.batch, a.large, a.groups, a.t1, a.t2, a.walk)

        t0 = time.perf_counter()
        total = count_primes(gpu, n, a.batch, a.large, a.groups, a.t1, a.t2, a.walk)
        secs = time.perf_counter() - t0
    print(f"GPUv5   N={n} primes={total} time={secs:.3f}s  "
          f"(chunk={a.seg_words * 4 // 1024}KB threads={a.threads} max batch={a.batch} "
          f"groups={a.groups} t1={a.t1} t2={a.t2} walk={a.walk}, compile {compile_secs:.2f}s)")


if __name__ == "__main__":
    try:
        main()
    except SettingsError as e:
        raise SystemExit(f"gpu_sieve5.py: error: {e}") from None
