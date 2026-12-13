"""T01: the known values of pi at powers of ten, through the unmodified command line in fresh processes.
The expected values are the published table (KNOWN below); primecount must agree with the table too.
Runs: 3 per bound up to 10^11, 5 at 10^12 and 10^13, 3 at 10^14. Usage: python test_known_counts.py [max_exponent]"""
import re
import subprocess
import sys
import time
import vlib

KNOWN = {10: 4, 100: 25, 1000: 168, 10**4: 1229, 10**5: 9592, 10**6: 78498, 10**7: 664579, 10**8: 5761455,
         10**9: 50847534, 10**10: 455052511, 10**11: 4118054813, 10**12: 37607912018,
         10**13: 346065536839, 10**14: 3204941750802}
top = int(sys.argv[1]) if len(sys.argv) > 1 else 14
log = vlib.Log("T01_known_counts")
for n, exp in KNOWN.items():
    if n > 10**top:
        continue
    log.check(n, exp, vlib.primecount_below(n), "published table vs primecount", note="reference cross-check")
    runs = 3 if n <= 10**11 or n == 10**14 else 5
    for i in range(runs):
        t = time.perf_counter()
        r = subprocess.run([sys.executable, vlib.SIEVE, str(n)], capture_output=True, text=True)
        wall = time.perf_counter() - t
        m = re.search(r"N=(\d+) primes=(\d+) time=([0-9.]+)s", r.stdout)
        ok = m and r.returncode == 0 and int(m.group(1)) == n
        got = int(m.group(2)) if ok else f"exit {r.returncode}: {(r.stdout + r.stderr).strip()[-120:]}"
        log.check(n, exp, got, "published table", wall=f"{wall:.3f}", run_index=i,
                  note=f"fresh process; counting call {m.group(3) if m else '?'} s; stderr {'empty' if not r.stderr.strip() else r.stderr.strip()[-80:]}")
    print(f"N={n}: {runs} runs done, mismatches so far {log.bad}", flush=True)
sys.exit(1 if log.done(f"Up to 10^{top}.") else 0)
