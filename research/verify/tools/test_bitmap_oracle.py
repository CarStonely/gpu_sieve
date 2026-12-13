"""T05: compare finished chunk bitmaps, bit by bit, with an independent CPU sieve.

For every wheel bit of every compared chunk whose number is below N:
    false positive = bit set, number composite        false negative = bit clear, number prime
Three kinds of bit are special by design and are checked separately instead:
    the number 1          (never crossed out; the counting step masks it)
    the pre-sieve primes  (each pattern clears its own primes; the host adds them back to the count)
    numbers >= N          (in the last chunk; the counting step masks them)

Usage: python test_bitmap_oracle.py [stage ...]   stages: exhaustive paths large  (default: all)
"""
import random
import sys
import time
import numpy as np
import sympy
import oracle
import vlib

SEED = 20261207
mod = vlib.load_sieve()
log = vlib.Log("T05_bitmap_oracle", SEED)
tot = dict(chunks=0, bits=0, false_pos=0, false_neg=0, special_bad=0, never_copied=0)
orcs = {}


def get_oracle(sw, th):
    if (sw, th) not in orcs:
        orcs[(sw, th)] = oracle.Oracle(mod, sw, th)
    return orcs[(sw, th)]


def compare(n, chunks, cfg_name, sw=None, th=None, expect_total=None, **kw):
    """Run the debug build for bound n, compare the listed chunks, log one row per chunk."""
    o = get_oracle(sw, th)
    groups = mod.GROUPS[:max(1, min(kw.get("groups", mod.DEFAULT_GROUPS), len(mod.GROUPS)))]
    pre = {p for g in groups for p in g}
    chunks = sorted(chunks)
    for at in range(0, len(chunks), o.cap):
        part = chunks[at:at + o.cap]
        total, maps = o.run(n, part, **kw)
        if expect_total is not None:
            log.check(n, expect_total, total, "primecount", cfg_name, note="count returned by the debug build")
        i = 0
        while i < len(part):                               # group neighbouring chunks: one reference block per group
            j = i
            while j + 1 < len(part) and part[j + 1] == part[j] + 1 and (j + 1 - i) * o.span < 2**26:
                j += 1
            lo, hi = part[i] * o.span, (part[j] + 1) * o.span
            ref = oracle.is_prime_block(lo, hi)
            for q in range(i, j + 1):
                c = part[q]
                words = maps[q]
                if np.all(words == 0x5A5A5A5A):
                    tot["never_copied"] += 1
                    log.check(n, "bitmap", "chunk never copied", "CPU sieve", cfg_name, note=f"chunk {c}")
                    continue
                got = oracle.decode(words)
                nums = oracle.numbers_of_bits(c, o.span, o.seg_bits)
                want = ref[nums - lo]
                below = nums < n
                special = (nums == 1) | np.isin(nums, list(pre))
                normal = below & ~special
                fp = int(np.count_nonzero(got & ~want & normal))
                fn = int(np.count_nonzero(~got & want & normal))
                sp_bad = 0
                if c == 0:
                    sp_bad += int(not got[0]) if n > 1 else 0                 # the bit of the number 1 stays set
                    sp_bad += int(np.count_nonzero(got & np.isin(nums, list(pre)) & below))   # pattern primes are cleared
                tot["chunks"] += 1
                tot["bits"] += int(np.count_nonzero(normal))
                tot["false_pos"] += fp
                tot["false_neg"] += fn
                tot["special_bad"] += sp_bad
                log.check(n, "0 fp, 0 fn, 0 special", f"{fp} fp, {fn} fn, {sp_bad} special", "CPU sieve", cfg_name,
                          note=f"chunk {c}; {int(np.count_nonzero(normal))} bits compared; numbers {c * o.span}..{min(n, (c + 1) * o.span) - 1}")
            i = j + 1


def n_chunks(n, span):
    return max(1, -(-n // span))


def stage_smoke():
    # Quick self-check of the harness: 3 * 10^7 in the default configuration (11 chunks, the last one partial).
    n = 3 * 10**7 + 11
    span = mod.SEG_WORDS * 32 // 8 * 30
    compare(n, range(n_chunks(n, span)), "default", expect_total=vlib.primecount_below(n))


def stage_exhaustive():
    # Every chunk of 10^10 in the default configuration: 3,400 chunks, primes up to 10^5, so the pattern,
    # four-per-warp, runs and walk paths all take part. (No bucket primes yet: they start at 686,336.)
    n = 10**10
    span = mod.SEG_WORDS * 32 // 8 * 30
    compare(n, range(n_chunks(n, span)), "default", expect_total=vlib.primecount_below(n))
    # A bound that is not a chunk multiple and ends on a prime: partial final chunk, prime endpoint.
    n = int(sympy.prevprime(3 * 10**9))
    compare(n, range(n_chunks(n, span)), "default", expect_total=vlib.primecount_below(n))
    compare(n + 1, [n_chunks(n + 1, span) - 1], "default", expect_total=vlib.primecount_below(n + 1))


def stage_paths():
    # Every chunk of 10^9 for settings that force each path, in two smaller chunk sizes. Every prime
    # above a low cut-off goes through buckets, so bucket-applied chunks are compared exhaustively too.
    ALL = 10**9
    settings = [("groups=1", dict(groups=1)), ("groups=8", dict(groups=8)),
                ("groups=3,large=5000,batch=7", dict(groups=3, large=5000, batch=7)),
                ("t1=all (one prime per warp)", dict(t1=ALL)), ("t2=all (four per warp)", dict(t1=0, t2=ALL)),
                ("runs only", dict(t1=0, t2=0, walk=ALL)), ("walk only", dict(t1=0, t2=0, walk=0)),
                ("large=120,walk=0,groups=6", dict(groups=6, large=120, walk=0)),
                ("large=700,walk=0", dict(large=700, walk=0)), ("batch=1", dict(batch=1)),
                ("groups=1,large=40000,batch=33", dict(groups=1, large=40000, batch=33))]
    n = 10**9 + 7                                      # prime bound, partial final chunk
    assert sympy.isprime(n)
    exp = vlib.primecount_below(n)
    for sw, th in ((6128, 512), (3072, 256)):
        span = sw * 32 // 8 * 30
        for name, kw in settings:
            compare(n, range(n_chunks(n, span)), f"seg_words={sw},threads={th},{name}", sw, th, expect_total=exp, **kw)
            print(f"  {sw}/{th} {name}: {tot}", flush=True)


def stage_large():
    # Default configuration at bounds where the bucket path is active: first and last chunks, the chunks
    # around batch boundaries, and seeded random chunks across the whole range.
    rng = random.Random(SEED)
    span = mod.SEG_WORDS * 32 // 8 * 30
    for n, k in ((10**12, 300), (10**13 + 37, 100), (10**14, 40)):
        nc = n_chunks(n, span)
        chunks = {0, 1, 2, nc - 3, nc - 2, nc - 1, 1023, 1024, 1025, 2047, 2048} | {rng.randrange(nc) for _ in range(k)}
        chunks |= {(rng.randrange(nc // 1024) * 1024 + d) for _ in range(6) for d in (-1, 0)}     # batch edges
        compare(n, [c for c in chunks if 0 <= c < nc], "default", expect_total=vlib.primecount_below(n))
        print(f"  N={n}: {tot}", flush=True)


stages = sys.argv[1:] or ["exhaustive", "paths", "large"]
for s in stages:
    t = time.time()
    {"smoke": stage_smoke, "exhaustive": stage_exhaustive, "paths": stage_paths, "large": stage_large}[s]()
    print(f"stage {s}: {time.time() - t:.0f} s, totals {tot}", flush=True)
bad = log.done(f"Stages {stages}. Chunks compared {tot['chunks']}, bits compared {tot['bits']}, false positives {tot['false_pos']}, "
               f"false negatives {tot['false_neg']}, special-bit failures {tot['special_bad']}, chunks never copied {tot['never_copied']}.")
sys.exit(1 if bad else 0)
