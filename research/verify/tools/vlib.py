"""Shared helpers for the verification tests of gpu_sieve5.py.

The references here are deliberately independent of the GPU program: none of
them imports it or uses its wheel tables or reciprocal arithmetic.

Contract under test: count_primes(gpu, N) = number of primes p with 2 <= p < N.
The reference programs compute pi(x) = number of primes <= x, so the expected
value for a bound N is pi(N - 1), and 0 for N = 0.
"""
import csv
import hashlib
import importlib.util
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VERIFY = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(VERIFY))
SIEVE = os.path.join(ROOT, "gpu_sieve5.py")
PRIMECOUNT = os.path.join(ROOT, "primecount_dl", "primecount.exe")
PRIMESIEVE = os.path.join(ROOT, "primesieve_dl", "primesieve.exe")
RESULTS = os.path.join(VERIFY, "results")
RAW = os.path.join(RESULTS, "raw_results.csv")
RAW_ARCHIVE = RAW + ".xz"     # the recorded rows as distributed; the tests append new rows to RAW
FIELDS = ["revision", "test_id", "configuration", "seed", "N", "expected", "actual", "pass",
          "reference", "wall_seconds", "run_index", "note"]


def revision():
    """First 16 hex digits of the SHA-256 of the program under test."""
    return hashlib.sha256(open(SIEVE, "rb").read()).hexdigest()[:16]


def load_sieve():
    spec = importlib.util.spec_from_file_location("gpu_sieve5", SIEVE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Counter:
    """count(N, seg_words, threads, **settings) with one compiled Gpu kept per chunk size."""

    def __init__(self):
        self.mod = load_sieve()
        self.gpus = {}

    def count(self, n, seg_words=None, threads=None, **kw):
        key = (seg_words or self.mod.SEG_WORDS, threads or self.mod.THREADS)
        if key not in self.gpus:
            self.gpus[key] = self.mod.Gpu(*key)
        return self.mod.count_primes(self.gpus[key], n, **kw)


# ---------------------------------------------------------------- references
def trial_is_prime(n):
    """Trial division. Only for very small n."""
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def simple_prefix_counts(limit):
    """below[N] = number of primes < N for 0 <= N <= limit, from a plain sieve of Eratosthenes.

    Plain Python over a bytearray: no wheel, no segmentation, nothing shared with the GPU code.
    """
    comp = bytearray(limit + 1)
    below = [0] * (limit + 1)
    c = 0
    for i in range(limit + 1):
        below[i] = c
        if i >= 2 and not comp[i]:
            c += 1
            if i * i <= limit:
                comp[i * i :: i] = b"\x01" * len(range(i * i, limit + 1, i))
    return below


def primecount_below(n):
    """Primes < n from primecount (combinatorial method, unrelated to sieving)."""
    if n <= 2:
        return 0
    out = subprocess.run([PRIMECOUNT, str(n - 1)], capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[-1])


def primesieve_below(n):
    """Primes < n from primesieve (an independent CPU sieve)."""
    if n <= 2:
        return 0
    out = subprocess.run([PRIMESIEVE, str(n - 1), "--quiet", "--no-status"], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        if line.strip().lower().startswith("primes"):
            return int(line.split(":")[1].replace(",", "").strip())
    return int(out.strip().splitlines()[-1].replace(",", ""))


# ------------------------------------------------------------------- logging
def raw_rows():
    """Every row of the raw results: the compressed archive first, if there is one, then the plain file."""
    import lzma
    for path, opener in ((RAW_ARCHIVE, lzma.open), (RAW, open)):
        if os.path.exists(path):
            with opener(path, "rt", encoding="utf-8", newline="") as f:
                yield from csv.reader(f)


class Log:
    """Appends one row per comparison to results/raw_results.csv and keeps a tally."""

    def __init__(self, test_id, seed=""):
        os.makedirs(RESULTS, exist_ok=True)
        self.test_id, self.seed, self.rev = test_id, seed, revision()
        self.n = self.bad = 0
        self.t0 = time.time()
        new = not os.path.exists(RAW)
        self.f = open(RAW, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS)
        if new:
            self.w.writeheader()
        self.fail_lines = []

    def check(self, n, expected, actual, reference, configuration="default", wall="", run_index="", note="", write=True):
        ok = expected == actual
        self.n += 1
        if not ok:
            self.bad += 1
            self.fail_lines.append(f"MISMATCH N={n} config={configuration} expected={expected} actual={actual} ref={reference} {note}")
            print(self.fail_lines[-1], flush=True)
        if write or not ok:
            self.w.writerow(dict(revision=self.rev, test_id=self.test_id, configuration=configuration, seed=self.seed,
                                 N=str(n), expected=str(expected), actual=str(actual), **{"pass": int(ok)},
                                 reference=reference, wall_seconds=wall, run_index=run_index, note=note))
        return ok

    def done(self, extra=""):
        self.f.close()
        line = (f"{self.test_id}: revision {self.rev}, {self.n} comparisons, {self.bad} mismatches, "
                f"{time.time() - self.t0:.0f} s. {extra}").strip()
        print(line, flush=True)
        with open(os.path.join(RESULTS, f"{self.test_id}.txt"), "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
            for x in self.fail_lines:
                f.write("    " + x + "\n")
        return self.bad


def gpu_state():
    q = "name,driver_version,temperature.gpu,power.draw,clocks.gr,utilization.gpu,memory.used"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return "nvidia-smi not available"
