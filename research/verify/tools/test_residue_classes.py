"""T16: primes per residue class modulo 120, against an independent CPU sieve.

A total can hide two errors that cancel. Here every run is checked in 32 separate sums, one per
residue class modulo 120 (see residue.py for why a word's bit positions are those classes), against
tools/residue_ref.py, a plain CPU sieve that shares nothing with the GPU program. The total is
checked against primecount as well, and the classes must add up to the total.

Stages:
  small    every bound 0..300 and bounds around chunk edges, four chunk sizes, several settings
  full     full-length runs: 10^10, 10^11, 10^12 and random bounds, all chunks of the run counted
  control  a build that hides one prime and invents another in the same chunk: the total stays
           right, and the test passes only if the class sums report exactly those two classes
  published    full-length runs to 10^10 .. 10^14, folded to classes modulo 4 and compared with the
               published counts of primes 4k+1 and 4k+3 below 10^n (OEIS A091098 and A091099). A CPU
               sieve by class is out of reach at this size; the published table is first checked
               against the CPU sieve where both exist.
  published15  the same for 10^15 (about 40 minutes)
Usage: python test_residue_classes.py [stage ...]    (default: small full control published)
"""
import random
import sys
import time

import numpy as np
import torch

import residue
import residue_ref
import vlib

SEED = 20261208
# Primes of the form 4k+1 and 4k+3 below 10^n, n = 10..15. OEIS A091098 and A091099, read on
# 7 December 2026; a(10)-a(16) are credited there to Robert G. Wilson v (2003). The prime 2 is in neither.
PUBLISHED_4K1 = {10: 227523275, 11: 2059020280, 12: 18803924340, 13: 173032709183,
                 14: 1602470783672, 15: 14922284735484}
PUBLISHED_4K3 = {10: 227529235, 11: 2059034532, 12: 18803987677, 13: 173032827655,
                 14: 1602470967129, 15: 14922285687184}
ALL = 10**9
PROCESSES = 12


def main():
    stages = sys.argv[1:] or ["small", "full", "control", "published"]
    rng = random.Random(SEED)
    mod = vlib.load_sieve()
    log = vlib.Log("T16_residue_classes", SEED)
    builds = {}
    pc = {}

    def build(sw, th):
        if (sw, th) not in builds:
            builds[(sw, th)] = residue.ResidueCounter(mod, sw, th)
        return builds[(sw, th)]

    def primecount(n):
        if n not in pc:
            pc[n] = vlib.primecount_below(n)
        return pc[n]

    def compare(n, want, total_ref, total_name, sw, th, kw, rows=True):
        """One run: 32 class sums, the total, and classes adding up to the total. rows=False: passing
        class comparisons are counted but not written to the raw file (mismatches always are)."""
        cfg = f"seg_words={sw},threads={th}," + ",".join(f"{k}={v}" for k, v in kw.items())
        t = time.perf_counter()
        total, got = build(sw, th).run(n, **kw)
        wall = f"{time.perf_counter() - t:.3f}"
        # The patterns cross out their own primes and the host adds them to the total: add them here too.
        groups = mod.GROUPS[:max(1, min(kw.get("groups", mod.DEFAULT_GROUPS), len(mod.GROUPS)))]
        pre = [p for g in groups for p in g if p < n]
        wrong = []
        for r in sorted(got):
            have = got[r] + sum(1 for p in pre if p % 120 == r)
            if not log.check(n, want.get(r, 0), have, "CPU sieve by class", cfg, wall=wall, note=f"class {r} mod 120", write=rows):
                wrong.append(r)
        log.check(n, total_ref, total, total_name, cfg, wall=wall, note="total of the same run")
        log.check(n, total, sum(got.values()) + len(pre) + sum(1 for p in (2, 3, 5) if p < n), "sum of the classes", cfg,
                  note="classes + pre-sieve primes + 2, 3, 5 must equal the total", write=rows)
        return total, wrong

    if "small" in stages:
        top = 10**8
        primes = residue_ref.primes_below(top)                 # independent CPU sieve, once
        classes_of = primes % 120
        settings = [dict(), dict(large=700, walk=0), dict(t1=ALL), dict(t1=0, t2=0, walk=ALL), dict(groups=1),
                    dict(groups=8), dict(batch=3, large=5000)]
        for sw, th in ((24512, 1024), (1001, 96), (8, 32), (1, 32)):
            span = sw * 120
            lim = top if sw == 24512 else 2 * 10**6
            bounds = sorted(set(range(0, 301)) | {span - 1, span, span + 1, span + 121, 5 * span + 17, 10**6 + 3, lim}
                            | {rng.randrange(2, lim) for _ in range(6)})
            for kw in settings:
                for n in bounds:
                    if n > lim or (kw and n <= 300 and n % 7):
                        continue                              # the tiny bounds: all of them for the default settings
                    k = int(np.searchsorted(primes, n))        # primes below n
                    sel = classes_of[:k][primes[:k] >= 7]
                    want = {r: int(v) for r, v in enumerate(np.bincount(sel, minlength=120).tolist()) if v}
                    compare(n, want, k, "CPU sieve total", sw, th, kw, rows=False)
            print(f"small seg_words={sw} threads={th}: {log.n} comparisons so far, {log.bad} mismatches", flush=True)

    if "full" in stages:
        def ref(n):
            got = residue_ref.stored(n)
            if got is None:
                t = time.time()
                got = residue_ref.reference(n, PROCESSES)
                residue_ref.store(n, got[0], got[1], time.time() - t, PROCESSES)
            return got

        runs = [(10**10, 24512, 1024, {}), (10**10, 24512, 1024, dict(large=200000)), (10**10, 24512, 1024, dict(batch=7)),
                (10**10, 16384, 1024, {}), (10**10, 12256, 768, dict(groups=2)),
                (10**11, 24512, 1024, {}), (10**12, 24512, 1024, {}), (10**12, 12256, 768, {})]
        runs += [(rng.randrange(10**9, 10**10), 24512, 1024, {}) for _ in range(4)]
        runs += [(rng.randrange(10**9, 10**10), 16384, 512, dict(large=300000, batch=100)) for _ in range(2)]
        for n, sw, th, kw in runs:
            want, total_ref = ref(n)
            log.check(n, primecount(n), total_ref, "CPU sieve total vs primecount", note="reference cross-check")
            total, wrong = compare(n, want, primecount(n), "primecount", sw, th, kw)
            print(f"full N={n} seg_words={sw} {kw}: total {total}, classes wrong: {wrong or 'none'}", flush=True)

    if "control" in stages:
        n = 10**9
        p = 10**6
        while not vlib.trial_is_prime(p):
            p += 1
        c = p + 1
        while vlib.trial_is_prime(c) or c % 2 == 0 or c % 3 == 0 or c % 5 == 0 or c % 120 == p % 120:
            c += 1
        want, total_ref = residue_ref.reference(n, PROCESSES)
        bad = residue.ResidueCounter(mod, swap=(p, c))
        total, got = bad.run(n)
        pre = [q for g in mod.GROUPS[:mod.DEFAULT_GROUPS] for q in g]
        diff = {r: got[r] + sum(1 for q in pre if q % 120 == r) - want.get(r, 0) for r in got}
        diff = {r: d for r, d in diff.items() if d}
        total_blind = total == primecount(n)
        seen = diff == {p % 120: -1, c % 120: 1}
        log.check(n, "total unchanged", "total unchanged" if total_blind else f"total {total}", "primecount",
                  note=f"control: prime {p} hidden and composite {c} counted, the total must not notice")
        log.check(n, "detected", "detected" if seen else f"NOT DETECTED {diff}", "CPU sieve by class",
                  note=f"control: classes {p % 120} and {c % 120} must be off by -1 and +1, nothing else")
        print(f"control: prime {p} (class {p % 120}) hidden, composite {c} (class {c % 120}) counted: "
              f"total {'unchanged' if total_blind else 'CHANGED'}, class differences {diff}", flush=True)
        del bad
        torch.cuda.empty_cache()

    exps = ([10, 11, 12, 13, 14] if "published" in stages else []) + ([15] if "published15" in stages else [])
    for e in exps:
        n = 10**e
        have = residue_ref.stored(n)
        if have is not None:       # the published table against the CPU sieve, where both exist
            cpu1 = sum(v for r, v in have[0].items() if r % 4 == 1) + 1      # + the prime 5
            cpu3 = sum(v for r, v in have[0].items() if r % 4 == 3) + 1      # + the prime 3
            log.check(n, PUBLISHED_4K1[e], cpu1, "published 4k+1 vs CPU sieve", note="reference cross-check")
            log.check(n, PUBLISHED_4K3[e], cpu3, "published 4k+3 vs CPU sieve", note="reference cross-check")
        t = time.perf_counter()
        total, got = build(mod.SEG_WORDS, mod.THREADS).run(n)
        wall = f"{time.perf_counter() - t:.3f}"
        pre = [p for g in mod.GROUPS[:mod.DEFAULT_GROUPS] for p in g]
        got1 = sum(v for r, v in got.items() if r % 4 == 1) + sum(1 for p in pre + [5] if p % 4 == 1)
        got3 = sum(v for r, v in got.items() if r % 4 == 3) + sum(1 for p in pre + [3] if p % 4 == 3)
        log.check(n, PUBLISHED_4K1[e], got1, "published (OEIS A091098)", wall=wall, note="primes 4k+1 below N, full-length run")
        log.check(n, PUBLISHED_4K3[e], got3, "published (OEIS A091099)", wall=wall, note="primes 4k+3 below N, full-length run")
        log.check(n, primecount(n), total, "primecount", wall=wall, note="total of the same run")
        print(f"published N=10^{e}: 4k+1 {got1} ({'ok' if got1 == PUBLISHED_4K1[e] else 'WRONG'}), "
              f"4k+3 {got3} ({'ok' if got3 == PUBLISHED_4K3[e] else 'WRONG'}), total {total}, {wall} s", flush=True)

    sys.exit(1 if log.done(f"Stages: {' '.join(stages)}.") else 0)


if __name__ == "__main__":
    main()
