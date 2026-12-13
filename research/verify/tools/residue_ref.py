"""Independent CPU reference for test T16: primes below N counted by residue class modulo 120.

A plain segmented sieve of Eratosthenes over the odd numbers, one flag per odd number, run on
several CPU processes. No wheel of 30, no buckets, no pre-sieve patterns and no reciprocal
arithmetic: it shares nothing with the GPU program except the definition of a prime, and it does
not import the GPU program.

Usage: python residue_ref.py N [processes]
Prints "class r count" for every residue r (0..119) that has primes p with 7 <= p < N and
p mod 120 = r, then "total t", the number of ALL primes below N (2, 3 and 5 included). The
result is also stored in results/residue_reference.json so that the test need not repeat it.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEG = 1 << 24            # odd numbers per segment
TASK = 8                 # segments per task handed to a worker
HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(os.path.dirname(HERE), "results", "residue_reference.json")
_base = None


def odd_primes_upto(limit):
    """Odd primes <= limit from a plain sieve, as a list of Python integers."""
    s = np.ones(limit + 1, dtype=bool)
    s[:2] = False
    for i in range(2, math.isqrt(limit) + 1):
        if s[i]:
            s[i * i::i] = False
    return [p for p in np.flatnonzero(s).tolist() if p > 2]


def _init(limit):
    global _base
    _base = odd_primes_upto(limit)


def segment_primes(s, n):
    """The odd primes below n in segment s, ascending. Segment s holds the odd numbers
    lo + 1, lo + 3, ... below min(lo + 2 * SEG, n), with lo = 2 * SEG * s."""
    lo = 2 * SEG * s
    hi = min(lo + 2 * SEG, n)
    cnt = (hi - lo) // 2                           # odd numbers x with lo < x < hi
    flag = np.ones(cnt, dtype=bool)
    if lo == 0 and cnt:
        flag[0] = False                            # the number 1 is not prime
    for p in _base:
        pp = p * p
        if pp >= hi:
            break
        m = (lo // p + 1) * p                      # first multiple of p above lo
        if m < pp:
            m = pp                                 # smaller multiples have a smaller prime factor
        if m % 2 == 0:
            m += p                                 # only odd multiples are stored
        flag[(m - lo - 1) // 2::p] = False
    return lo + 2 * np.flatnonzero(flag) + 1


def count_segments(job):
    """Segments first..last-1 of a count below n -> (120 class counts as a list, number of odd primes)."""
    first, last, n = job
    classes = np.zeros(120, dtype=np.int64)
    total = 0
    for s in range(first, last):
        nums = segment_primes(s, n)
        total += len(nums)
        classes += np.bincount(nums[nums >= 7] % 120, minlength=120)
    return classes.tolist(), total


def primes_below(n):
    """All primes below n as one ascending array (one process; meant for n up to a few hundred million)."""
    _init(math.isqrt(n) + 1)
    parts = [np.array([2] if n > 2 else [], dtype=np.int64)]
    parts += [segment_primes(s, n) for s in range(-(-n // (2 * SEG)))]
    return np.concatenate(parts)


def reference(n, processes=1):
    """({r: count of primes p with 7 <= p < n and p % 120 == r}, number of all primes below n)."""
    n = int(n)
    limit = math.isqrt(n) + 1
    n_segs = -(-n // (2 * SEG))
    jobs = [(a, min(a + TASK, n_segs), n) for a in range(0, n_segs, TASK)]
    classes = np.zeros(120, dtype=np.int64)
    total = 1 if n > 2 else 0                      # the prime 2 is not an odd number
    if processes <= 1 or len(jobs) == 1:
        _init(limit)
        results = map(count_segments, jobs)
        for c, t in results:
            classes += np.array(c, dtype=np.int64)
            total += t
    else:
        with ProcessPoolExecutor(processes, initializer=_init, initargs=(limit,)) as ex:
            for c, t in ex.map(count_segments, jobs, chunksize=1):
                classes += np.array(c, dtype=np.int64)
                total += t
    return {r: int(v) for r, v in enumerate(classes.tolist()) if v}, total


def stored(n):
    """The stored reference for n, or None."""
    if os.path.exists(STORE):
        e = json.load(open(STORE, encoding="utf-8")).get(str(n))
        if e:
            return {int(r): v for r, v in e["classes"].items()}, e["total"]
    return None


def store(n, classes, total, seconds, processes):
    data = json.load(open(STORE, encoding="utf-8")) if os.path.exists(STORE) else {}
    data[str(n)] = dict(classes={str(r): v for r, v in sorted(classes.items())}, total=total,
                        seconds=round(seconds, 1), processes=processes,
                        computed=time.strftime("%Y-%m-%d %H:%M:%S"), by="tools/residue_ref.py")
    os.makedirs(os.path.dirname(STORE), exist_ok=True)
    json.dump(data, open(STORE, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    n = int(sys.argv[1])
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    t0 = time.time()
    classes, total = reference(n, procs)
    secs = time.time() - t0
    for r, v in sorted(classes.items()):
        print(f"class {r} {v}")
    print(f"total {total}")
    store(n, classes, total, secs, procs)
    print(f"N={n}: {secs:.1f} s on {procs} processes, stored in {os.path.relpath(STORE, os.path.dirname(HERE))}", file=sys.stderr)
