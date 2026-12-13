"""T04: bounds at and around every structural boundary of the program.

For each boundary B the bounds B + d, d in {-31, -2, -1, 0, 1, 2, 31}, are counted and compared
with primecount (and with a plain sieve table where B is small). The boundary values are computed
from the constants of the program under test, read from the loaded module, not typed in here.

Three configurations, so that chunk, batch and bucket boundaries also occur at small numbers:
  default                                   96 KB chunks, 1,024 per batch, buckets from 686,336
  small batch, low cut-off                  default chunk, batch=7, large=5000, groups=3
  small chunk, low cut-off, walk only       3,072-word chunks, 256 threads, large=700, walk=0
"""
import sys
import sympy
import vlib

D = (-31, -2, -1, 0, 1, 2, 31)
c = vlib.Counter()
m = c.mod
log = vlib.Log("T04_boundaries")
table = vlib.simple_prefix_counts(10**7)
ref_cache = {}


def expected(n):
    if n <= 10**7:
        return table[n], "plain sieve"
    if n not in ref_cache:
        ref_cache[n] = vlib.primecount_below(n)
    return ref_cache[n], "primecount"


def around(b, label, cfg_name, sw=None, th=None, **kw):
    for d in D:
        n = b + d
        if 0 <= n <= m.MAX_N:
            exp, ref = expected(n)
            log.check(n, exp, c.count(n, sw, th, **kw), ref, cfg_name, note=f"{label}; B={b} d={d}")


def primes_near(x):
    """The two primes below x and the two from x on."""
    a = int(sympy.prevprime(x))
    b = int(sympy.nextprime(x - 1))
    return [int(sympy.prevprime(a)), a, b, int(sympy.nextprime(b))]


CONFIGS = [("default", None, None, {}),
           ("batch=7,large=5000,groups=3", None, None, dict(batch=7, large=5000, groups=3)),
           ("seg_words=3072,threads=256,large=700,walk=0", 3072, 256, dict(large=700, walk=0))]

for name, sw, th, kw in CONFIGS:
    seg_bits = (sw or m.SEG_WORDS) * 32
    span = seg_bits // 8 * 30                       # numbers per chunk
    batch = kw.get("batch", m.MAX_BATCH)
    large = kw.get("large", seg_bits * 7 // 8)
    groups = m.GROUPS[:kw.get("groups", m.DEFAULT_GROUPS)]
    t2, walk = m.T2, kw.get("walk", m.WALK)
    args = (name, sw, th)

    # Wheel: the first periods of 30, and the special primes 2, 3, 5.
    for b in (0, 2, 3, 5, 7, 30, 60, 90, 120, 210, 2310, 30030):
        around(b, "wheel period / wheel primes", *args, **kw)
    # Bitmap words: 32 wheel bits = 120 numbers. First words, a late word, the last word of chunk 1.
    for k in (1, 2, 3, 1000, seg_bits // 32 - 1):
        around(120 * k, "bitmap word boundary", *args, **kw)
    # Chunks: first, second, third boundary and a later one. A bound just past a boundary gives a
    # final chunk holding one or two numbers; just before gives an almost full one.
    for j in (1, 2, 3, 10):
        around(span * j, "chunk boundary / partial final chunk", *args, **kw)
    # Batches: after the first, second and third batch (the third starts above 2^32 in the default set-up).
    for j in (1, 2, 3):
        if span * batch * j <= 2 * 10**10:
            around(span * batch * j, "batch boundary / partial final batch", *args, **kw)
            around(span * (batch * j + 1), "one chunk into a new batch", *args, **kw)
    # Pre-sieve patterns: period of each group in numbers = 30 * product of its primes.
    for g in groups:
        period = 30 * g[0] * g[1] * g[2]
        around(period, f"pattern period of {g}", *args, **kw)
        around(2 * period, f"pattern period of {g} x2", *args, **kw)
    # Prime squares: pattern primes, the first medium primes, and primes on each side of every
    # threshold (four-per-warp, walk, bucket cut-off). Also the largest prime the base list needs changes at p^2.
    sq = [7, 11, 13, 17, 47, 53, 59, 61, 67] + primes_near(t2) + (primes_near(walk) if walk > 100 else []) + primes_near(large)
    for g in groups:
        sq += list(g)
    for p in sorted(set(sq)):
        around(p * p, f"square of prime {p}", *args, **kw)
    # Products of two neighbouring primes at the cut-off (composites whose smallest factor is a bucket prime).
    pl = primes_near(large)
    around(pl[1] * pl[2], "product of the primes on each side of the bucket cut-off", *args, **kw)
    # Integer boundaries: numbers, wheel-bit indices and chunk numbers crossing powers of two.
    for b in (2**16, 2**31, 2**32, 2**33):
        around(b, "power of two (numbers)", *args, **kw)
    for b in (2**31 * 30 // 8, 2**32 * 30 // 8):
        around(b, "wheel-bit index crosses a power of two", *args, **kw)
    print(f"{name}: {log.n} comparisons so far, {log.bad} mismatches", flush=True)

# Larger bounds, default configuration only (each costs up to a second).
for b in (2**36, 2**40, 10**12):
    for d in (-1, 0, 1):
        exp, ref = expected(b + d)
        log.check(b + d, exp, c.count(b + d), ref, "default", note=f"large power; B={b} d={d}")
sys.exit(1 if log.done() else 0)
