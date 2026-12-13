"""Window runs (see window.py): first validated against full runs, then used for bounds up to 10^15.

Stage validate: for bounds where a full run is cheap, the window run must give bit-identical bitmaps
for its chunks and the count primecount predicts for its range.
Stage high: bounds from 10^14 to 10^15 (the largest accepted), counts for the last two batches
against primecount, and bitmaps of sampled chunks against an independent CPU sieve.
"""
import random
import sys
import time
import numpy as np
import sympy
import oracle
import vlib
import window

SEED = 20261207
rng = random.Random(SEED)
mod = vlib.load_sieve()
log = vlib.Log("T05b_window", SEED)
orcs = {}
tot = dict(chunks=0, bits=0, fp=0, fn=0)


def orc(sw=None, th=None):
    if (sw, th) not in orcs:
        orcs[(sw, th)] = oracle.Oracle(mod, sw, th)
    return orcs[(sw, th)]


def addback(n, kw):
    groups = mod.GROUPS[:max(1, min(kw.get("groups", mod.DEFAULT_GROUPS), len(mod.GROUPS)))]
    return sum(1 for p in (2, 3, 5) if p < n) + sum(1 for g in groups for p in g if p < n)


def window_run(n, batches, chunks_of, cfg, sw=None, th=None, **kw):
    """Run the last `batches` batches of a count to n. Returns (window start, count, chunk list, bitmaps)."""
    o = orc(sw, th)
    starts = window.batch_starts(mod, o.gpu, n, **kw)
    lo = starts[max(0, len(starts) - batches)]
    first_chunk, last_chunk = lo // o.span, max(1, -(-n // o.span)) - 1
    chunks = chunks_of(first_chunk, last_chunk)
    o.sel[0] = len(chunks)
    o.sel[1:1 + len(chunks)] = oracle.torch.tensor(chunks, dtype=oracle.torch.int64)
    o.dump.fill_(0x5A5A5A5A)
    w = window.WindowGpu(o.gpu, lo)
    count = mod.count_primes(w, n, **kw)
    oracle.torch.cuda.synchronize()
    maps = o.dump[: len(chunks) * o.seg_words].cpu().numpy().view(np.uint32).reshape(len(chunks), o.seg_words).copy()
    exp = vlib.primecount_below(n) - (vlib.primecount_below(lo) if lo > 0 else 0) + (addback(n, kw) if lo > 0 else 0)
    log.check(n, exp, count, "primecount", cfg, note=f"window from {lo} ({w.launched_batches} of {len(starts)} batches launched)")
    return lo, count, chunks, maps, o


def check_bitmaps(n, chunks, maps, o, cfg):
    for c, words in zip(chunks, maps):
        lo = c * o.span
        ref = oracle.is_prime_block(lo, lo + o.span)
        got = oracle.decode(words)
        nums = oracle.numbers_of_bits(c, o.span, o.seg_bits)
        normal = (nums < n) & (nums > 103)
        want = ref[nums - lo]
        fp, fn = int(np.count_nonzero(got & ~want & normal)), int(np.count_nonzero(~got & want & normal))
        tot["chunks"] += 1; tot["bits"] += int(np.count_nonzero(normal)); tot["fp"] += fp; tot["fn"] += fn
        log.check(n, "0 fp, 0 fn", f"{fp} fp, {fn} fn", "CPU sieve", cfg, note=f"window chunk {c}, numbers from {lo}")


def stage_validate():
    cases = [(10**11, 5, "default", None, None, {}),
             (10**12 + 39, 2, "default", None, None, {}),
             (3 * 10**9 + 1, 3, "seg_words=3072,threads=256,large=700,walk=0,batch=64", 3072, 256, dict(large=700, walk=0, batch=64)),
             (5 * 10**9, 4, "seg_words=6128,threads=512,groups=3,large=5000,batch=128", 6128, 512, dict(groups=3, large=5000, batch=128))]
    for n, batches, cfg, sw, th, kw in cases:
        pick = lambda a, b: sorted(set(list(range(a, min(a + 300, b + 1))) + list(range(max(a, b - 299), b + 1))))
        lo, count, chunks, maps, o = window_run(n, batches, pick, cfg, sw, th, **kw)
        full_count, full_maps = o.run(n, chunks, **kw)
        same = bool(np.array_equal(maps, full_maps))
        log.check(n, "identical", "identical" if same else "DIFFERENT", "full run of the same build", cfg,
                  note=f"{len(chunks)} chunk bitmaps of the window run against the full run")
        log.check(n, vlib.primecount_below(n), full_count, "primecount", cfg, note="full run")
        print(f"validate N={n} {cfg}: window from {lo}, bitmaps {'identical' if same else 'DIFFERENT'}", flush=True)


def stage_high():
    top = mod.MAX_N
    pp = int(sympy.prevprime(top))
    bounds = [top, top - 1, pp, pp + 1, 10**14 + 1, 999_999_999_999_999] + [rng.randrange(10**14, top) for _ in range(6)]
    for i, n in enumerate(bounds):
        t = time.time()
        if i in (0, 2, 7, 9):            # bitmaps too: the last chunks and random chunks of the window
            pick = lambda a, b: sorted({b, b - 1, b - 2, a, a + 1} | {rng.randrange(a, b + 1) for _ in range(12)})
            lo, count, chunks, maps, o = window_run(n, 2, pick, "default")
            check_bitmaps(n, chunks, maps, o, "default")
        else:
            window_run(n, 2, lambda a, b: [b], "default")
        print(f"high N={n}: {time.time() - t:.0f} s, totals {tot}, mismatches so far {log.bad}", flush=True)


for s in sys.argv[1:] or ["validate", "high"]:
    {"validate": stage_validate, "high": stage_high}[s]()
sys.exit(1 if log.done(f"Bitmap chunks {tot['chunks']}, bits {tot['bits']}, false positives {tot['fp']}, false negatives {tot['fn']}.") else 0)
