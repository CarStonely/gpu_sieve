"""T02: every bound N from 0 to LIMIT against a plain CPU sieve, plus the step test
count(N+1) - count(N) == 1 exactly when N is prime (so a prime bound is excluded)."""
import sys
import vlib

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
CONFIGS = [(None, None, LIMIT), (12256, 768, 10000), (6128, 512, 10000), (3072, 256, 10000)]
below = vlib.simple_prefix_counts(LIMIT + 1)
c = vlib.Counter()
log = vlib.Log("T02_small_prefixes")
step_bad = 0
for sw, th, lim in CONFIGS:
    cfg = "default" if sw is None else f"seg_words={sw},threads={th}"
    got = [c.count(n, sw, th) for n in range(lim + 2)]
    for n in range(lim + 1):
        log.check(n, below[n], got[n], "plain sieve", cfg)
        if (got[n + 1] - got[n] == 1) != vlib.trial_is_prime(n) or got[n + 1] - got[n] not in (0, 1):
            step_bad += 1
            print("STEP MISMATCH", cfg, n, got[n], got[n + 1], flush=True)
for p in (2, 3, 5, 7, 11, 13, 47, 53, 9973):          # a prime bound is not counted, the next bound counts it
    assert vlib.trial_is_prime(p)
    log.check(p, below[p], c.count(p), "plain sieve", note="prime endpoint excluded")
    log.check(p + 1, below[p] + 1, c.count(p + 1), "plain sieve", note="prime endpoint + 1 includes it")
sys.exit(1 if log.done(f"Step test failures: {step_bad}.") + step_bad else 0)
