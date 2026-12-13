"""T10: identical output on repeated runs.
  a  20 counts of 3 * 10^10 in one process with the debug build: count and SHA-256 of 600 chunk bitmaps each time
  b  20 counts of 10^10 in 20 fresh processes
  c  10 counts of 10^13 in one process
  d  a bucket-heavy small configuration, 20 times in one process, count and bitmap hash
Usage: python test_determinism.py [a b c d]"""
import hashlib
import re
import subprocess
import sys
import oracle
import vlib

mod = vlib.load_sieve()
log = vlib.Log("T10_determinism")


def hashed(o, n, chunks, runs, cfg, **kw):
    exp = vlib.primecount_below(n)
    seen = set()
    for i in range(runs):
        total, maps = o.run(n, chunks, **kw)
        h = hashlib.sha256(maps.tobytes()).hexdigest()
        seen.add(h)
        log.check(n, exp, total, "primecount", cfg, run_index=i, note=f"bitmap hash {h[:16]}")
    log.check(n, 1, len(seen), "repeat runs", cfg, note=f"distinct hashes over {runs} runs of {len(chunks)} chunk bitmaps")
    print(f"{cfg} N={n}: {runs} runs, {len(seen)} distinct bitmap hash(es)", flush=True)


which = sys.argv[1:] or ["a", "b", "c", "d"]
if "a" in which:
    o = oracle.Oracle(mod)
    nc = -(-3 * 10**10 // o.span)
    hashed(o, 3 * 10**10, list(range(0, 300)) + list(range(nc - 300, nc)), 20, "default")
if "d" in which:
    o = oracle.Oracle(mod, 3072, 256)
    nc = -(-10**9 // o.span)
    hashed(o, 10**9, list(range(0, 500)) + list(range(nc - 500, nc)), 20,
           "seg_words=3072,threads=256,large=700,walk=0,batch=64", large=700, walk=0, batch=64)
if "b" in which:
    exp = vlib.primecount_below(10**10)
    for i in range(20):
        r = subprocess.run([sys.executable, vlib.SIEVE, "1e10"], capture_output=True, text=True)
        m = re.search(r"primes=(\d+)", r.stdout)
        log.check(10**10, exp, int(m.group(1)) if m else f"exit {r.returncode}", "primecount", run_index=i, note="fresh process")
    print("b: 20 fresh processes done", flush=True)
if "c" in which:
    c = vlib.Counter()
    exp = vlib.primecount_below(10**13)
    for i in range(10):
        log.check(10**13, exp, c.count(10**13), "primecount", run_index=i, note="one process")
    print("c: 10 runs of 10^13 done", flush=True)
sys.exit(1 if log.done(f"Parts {which}.") else 0)
