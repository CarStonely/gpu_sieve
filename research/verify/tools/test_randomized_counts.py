"""T03: seeded random bounds against independent references.
  <= 10^7        plain CPU sieve table (all), primecount (every 10th)
  10^7 - 10^10   primecount and primesieve
  10^10 - 10^12  primecount and primesieve
  10^12 - 10^14  primecount
Half of each band is sampled log-uniformly, half uniformly; one bound in five is moved to a prime
(found with sympy, which is unrelated to the GPU code) and one in five to a prime + 1."""
import math
import random
import sys
import time
import sympy
import vlib

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261207
BANDS = [(2, 10**7, 1000), (10**7, 10**10, 100), (10**10, 10**12, 20), (10**12, 10**14, 8)]
rng = random.Random(SEED)
table = vlib.simple_prefix_counts(10**7)
c = vlib.Counter()
log = vlib.Log("T03_randomized", SEED)
for lo, hi, k in BANDS:
    for i in range(k):
        n = int(math.exp(rng.uniform(math.log(lo), math.log(hi)))) if i % 2 == 0 else rng.randrange(lo, hi)
        kind = "composite or prime as drawn"
        if i % 5 == 3:
            n, kind = int(sympy.prevprime(n)) if n > 3 else 3, "prime endpoint"
        elif i % 5 == 4:
            n, kind = (int(sympy.prevprime(n)) if n > 3 else 3) + 1, "prime + 1"
        n = min(n, hi)
        t = time.perf_counter()
        got = c.count(n)
        wall = f"{time.perf_counter() - t:.3f}"
        if hi <= 10**7:
            log.check(n, table[n], got, "plain sieve", wall=wall, note=kind)
            if i % 10 == 0:
                log.check(n, vlib.primecount_below(n), got, "primecount", wall=wall, note=kind)
        else:
            log.check(n, vlib.primecount_below(n), got, "primecount", wall=wall, note=kind)
            if hi <= 10**12:
                log.check(n, vlib.primesieve_below(n), got, "primesieve", wall=wall, note=kind)
    print(f"band up to {hi:.0e} done: {log.n} comparisons, {log.bad} mismatches", flush=True)
sys.exit(1 if log.done(f"Seed {SEED}.") else 0)
