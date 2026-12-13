"""T06: every legal configuration must return the same, correct count.

Chunk size x threads x settings x bounds, each count compared with primecount (not with the default
GPU build). The legal ranges come from the program's own assumptions:
  threads     a multiple of 32, at most 1,024 (CUDA's limit per block)
  seg_words   at least 1; at most 24,512 (the 96 KB of shared memory a block may have)
  batch       1 .. 1,024          groups 1 .. 8          thresholds t1, t2, walk, large: any value
Settings that force each kernel path, including the normally disabled one-prime-per-warp path, are in
the list. Bounds are chosen per chunk size so that several chunks, a partial last chunk and (where the
cut-off allows) bucket activity occur.
"""
import random
import sys
import time
import vlib

SEED = 20261207
rng = random.Random(SEED)
c = vlib.Counter()
log = vlib.Log("T06_config_invariance", SEED)
ALL = 10**9
SETTINGS = [dict(), dict(groups=1), dict(groups=2), dict(groups=8), dict(groups=3, large=5000, batch=7),
            dict(t1=ALL), dict(t1=0, t2=ALL), dict(t1=0, t2=0, walk=ALL), dict(t1=0, t2=0, walk=0),
            dict(t1=300, t2=3000, walk=30000, large=2000000), dict(batch=1), dict(batch=2), dict(batch=1023),
            dict(groups=6, large=120, walk=0), dict(large=700, walk=0), dict(large=3000, t2=0, walk=10**9),
            dict(groups=1, large=40000, batch=33), dict(large=0), dict(large=10**9), dict(bucket_threads=64),
            dict(bucket_threads=1024, large=2000), dict(t1=100, t2=100, walk=100)]
CHUNKS = [(24512, 1024), (24512, 512), (24512, 128), (16384, 1024), (12256, 768), (8192, 256), (6128, 512),
          (3072, 256), (3072, 128), (1024, 64), (1001, 96), (512, 32), (40, 32), (8, 32), (1, 32)]
ref = {}


def expected(n):
    if n not in ref:
        ref[n] = vlib.primecount_below(n)
    return ref[n]


for sw, th in CHUNKS:
    span = sw * 120
    top = 10**10 if sw >= 12256 else 10**9 if sw >= 3072 else 3 * 10**7 if sw >= 512 else 2 * 10**6
    bounds = sorted({0, 1, 2, 3, 6, 7, 8, 30, 31, 49, 50, 121, 1000, span - 1, span, span + 1, 5 * span + 17, 10**6, top}
                    | {rng.randrange(2, top) for _ in range(5)} | {int(10 ** rng.uniform(3, len(str(top)) - 1)) for _ in range(4)})
    t = time.time()
    for kw in SETTINGS:
        cfg = f"seg_words={sw},threads={th}," + ",".join(f"{k}={v}" for k, v in kw.items())
        for n in bounds:
            if n == top and (kw.get("large", 1) == 0 or kw.get("large") == 120) and top > 10**9:
                continue                      # everything through buckets at 10^10 would take minutes per run
            log.check(n, expected(n), c.count(n, sw, th, **kw), "primecount", cfg)
    print(f"seg_words={sw} threads={th}: {log.n} comparisons so far, {log.bad} mismatches, {time.time() - t:.0f} s", flush=True)
sys.exit(1 if log.done(f"{len(CHUNKS)} chunk/thread shapes x {len(SETTINGS)} settings.") else 0)
