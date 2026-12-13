"""T09 (input side): exact parsing of the bound, and clear refusal of everything outside the supported range.

  P  parse_limit(): accepted texts give exactly the intended integer; everything else raises.
  A  count_primes(): floats, negatives and bounds above MAX_N are refused; integer types are accepted.
  C  the command line itself: exit status and message for bad input, a count for good input.
  G  illegal chunk/thread shapes are refused with SettingsError instead of producing a number.
  H  settings that would overflow a field are refused; out-of-range batch/groups/large are clamped and still correct.
  I  the command line prints a one-line error for a refused setting.
  J  settings that are not whole numbers (floats, NaN, infinity, text) are refused; integer types are accepted.
"""
import argparse
import random
import subprocess
import sys
import numpy as np
import vlib

SEED = 20261207
rng = random.Random(SEED)
mod = vlib.load_sieve()
log = vlib.Log("T09_input_bounds", SEED)
MAX = mod.MAX_N


def parsed(text):
    try:
        return mod.parse_limit(text)
    except argparse.ArgumentTypeError:
        return "refused"


# ---- P: exactness. Plain digits, and scientific notation written out to the last digit.
vals = [0, 1, 2, 3, 10, 2**31 - 1, 2**31, 2**31 + 1, 2**32 - 1, 2**32, 2**32 + 1, 10**15 - 1, 10**15,
        999_999_999_999_989, 123_456_789_012_345] + [rng.randrange(0, MAX + 1) for _ in range(2000)]
for v in vals:
    log.check(v, v, parsed(str(v)), "exact integer", note="plain digits", write=False)
    s = str(v)
    sci = (s[0] + "." + s[1:] + "e" + str(len(s) - 1)) if len(s) > 1 else s + "e0"       # 123 -> 1.23e2
    log.check(v, v, parsed(sci), "exact integer", note=f"scientific form {sci}", write=False)
for text, want in [("1e6", 10**6), ("1E6", 10**6), ("2.5e3", 2500), ("+7", 7), ("1e15", 10**15), ("0.5e1", 5), ("007", 7),
                   ("1e+3", 1000), ("1000000000000000", 10**15), ("0e5", 0), ("12.0", 12)]:
    log.check(text, want, parsed(text), "exact integer", note="accepted form")
# ---- P: refusals. Above the limit (including the first integers a float cannot hold), fractions, signs, junk.
for text in ["1000000000000001", "1e16", str(2**53 - 1), str(2**53), str(2**53 + 1), str(2**63), str(2**64), "1e99999999999999999999",
             "-1", "-5", "-0", "1.5", "1e-1", "2.5e0", "0.1", "abc", "", " ", "1 000", "1,000", "1_000", " 5", "5 ", "0x10", "1e", "e5",
             ".5", "5.", "++5", "inf", "nan", "Infinity", "1e1e1", "１２３", "١٢", "1/2", "10**3", "1e3.0"]:
    log.check(repr(text), "refused", parsed(text), "specification", note="must be refused")

# ---- A: the function itself.
c = vlib.Counter()
gpu = mod.Gpu()


def api(n):
    try:
        return mod.count_primes(gpu, n)
    except (TypeError, ValueError) as e:
        return type(e).__name__


for n, want in [(1e6, "TypeError"), (1000000.0, "TypeError"), ("1000", "TypeError"), (None, "TypeError"), (-1, "ValueError"), (-10**20, "ValueError"),
                (MAX + 1, "ValueError"), (2**64, "ValueError"), (np.int64(10**6), 78498), (np.uint32(100), 25), (0, 0), (1, 0), (2, 0), (3, 1), (True, 0)]:
    log.check(repr(n), want, api(n), "specification", note="count_primes argument check")

# ---- C: the command line, in fresh processes.
for arg, want in [("100", "primes=25 "), ("1e6", "primes=78498 "), ("0", "primes=0 "), ("2", "primes=0 "), ("3", "primes=1 "), ("2.5e3", "primes=367 "),
                  ("1.5", "error"), ("1e16", "error"), ("abc", "error"), ("-5", "error"), (str(2**53 + 1), "error")]:
    r = subprocess.run([sys.executable, vlib.SIEVE, arg], capture_output=True, text=True)
    out = r.stdout + r.stderr
    got = want if (want in out and ((want == "error") == (r.returncode != 0))) else f"exit {r.returncode}: {out.strip()[-80:]}"
    log.check(repr(arg), want, got, "specification", note="command line")

# ---- G: illegal shapes. Each must be refused with the program's own SettingsError; none may return a count.
for sw, th, why in [(24512, 100, "threads not a multiple of 32"), (24512, 2048, "more than 1,024 threads"), (30000, 1024, "chunk larger than shared memory"),
                    (0, 1024, "empty chunk"), (-8, 1024, "negative chunk"), (24512, 0, "no threads"), (24512, -32, "negative threads"),
                    (24512.0, 1024, "chunk size not an integer"), (24512, 16, "fewer than 32 threads"),
                    (8947849, 1024, "chunk span would not fit the kernel's 32-bit offsets")]:
    try:
        g = mod.Gpu(sw, th)
        got = f"returned {mod.count_primes(g, 10**6)}"
    except (mod.SettingsError, TypeError) as e:
        got = type(e).__name__
        why += f" ({str(e)[:70]})"
    except Exception as e:                      # any other error type counts as a failure of the check
        got = f"unexpected {type(e).__name__}: {str(e)[:60]}"
    log.check(f"seg_words={sw},threads={th}", "TypeError" if isinstance(sw, float) else "SettingsError", got, "specification", note=why)
    print(f"shape {sw}/{th}: {got} - {why}", flush=True)

# ---- H: settings that would overflow a field. Refused before any kernel runs.
for kw, n, why in [(dict(large=100), 10**15, "multiplier would need more than 43 bits"),
                   (dict(large=10**9), 10**15, "more medium primes than the work-item table holds"),
                   (dict(bucket_threads=100), 10**9, "bucket threads not a multiple of 32"),
                   (dict(bucket_threads=0), 10**9, "no bucket threads"),
                   (dict(bucket_threads=2048), 10**9, "more than 1,024 bucket threads")]:
    try:
        got = f"returned {mod.count_primes(gpu, n, **kw)}"
    except mod.SettingsError as e:
        got = "SettingsError"
        why += f" ({str(e)[:70]})"
    except Exception as e:
        got = f"unexpected {type(e).__name__}: {str(e)[:60]}"
    log.check(f"N={n},{kw}", "SettingsError", got, "specification", note=why)
    print(f"setting {kw} at {n}: {got} - {why}", flush=True)
# Out-of-range settings that are clamped by design must still give the right count.
for kw in (dict(batch=0), dict(batch=-5), dict(batch=10**6), dict(groups=0), dict(groups=-3), dict(groups=99), dict(large=-1), dict(large=10**18)):
    log.check(f"N=10^8,{kw}", 5761455, mod.count_primes(gpu, 10**8, **kw), "published table", note="clamped setting")

# ---- J: a setting that is not a whole number is refused, never rounded or compared as a float. (Up to release
# 76067142da67bc0b large=NaN was accepted and dropped every sieving prime: 13,912 "primes" below 10^5.)
for kw in (dict(large=float("nan")), dict(large=1000.5), dict(large=1e6), dict(large="1000"), dict(large=float("inf")),
           dict(batch=2.0), dict(groups=2.0), dict(t1=float("nan")), dict(t2=600.0), dict(walk=float("inf")),
           dict(bucket_threads=512.0)):
    try:
        got = f"returned {mod.count_primes(gpu, 10**6, **kw)}"
    except TypeError:
        got = "TypeError"
    except Exception as e:
        got = f"unexpected {type(e).__name__}: {str(e)[:60]}"
    log.check(f"N=10^6,{kw}", "TypeError", got, "specification", note="non-integer setting")
    print(f"setting {kw}: {got}", flush=True)
# Integer types other than int are accepted and give the right count.
for kw in (dict(large=np.int64(5000)), dict(batch=np.int32(7)), dict(groups=np.uint8(2)), dict(t2=np.int64(300))):
    log.check(f"N=10^6,{kw}", 78498, mod.count_primes(gpu, 10**6, **kw), "published table", note="integer-like setting")

# ---- I: the command line reports a refused setting as an error line, exit code 1, no traceback.
for extra in (["--threads", "100"], ["--seg-words", "0"], ["--seg-words", "30000"]):
    r = subprocess.run([sys.executable, vlib.SIEVE, "1e6"] + extra, capture_output=True, text=True)
    got = "clean error" if (r.returncode == 1 and "error:" in r.stderr and "Traceback" not in r.stderr and "primes=" not in r.stdout)         else f"exit {r.returncode}: {(r.stdout + r.stderr).strip()[-80:]}"
    log.check(" ".join(extra), "clean error", got, "specification", note="command line refusal")
sys.exit(1 if log.done() else 0)
