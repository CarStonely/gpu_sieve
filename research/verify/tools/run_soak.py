"""T11: long mixed-size run with resource monitoring. One persistent process counts random bounds in random
legal configurations for MINUTES minutes; every count is checked against primecount. Every 25th iteration a
fresh process is run too, and every 40th an invalid input is fed in to check that the process recovers.
Memory (process, PyTorch, GPU as nvidia-smi sees it), temperature, power and clock are logged per iteration
to results/soak.csv. Usage: python run_soak.py [minutes]"""
import csv
import ctypes
import ctypes.wintypes
import os
import random
import re
import subprocess
import sys
import time
import torch
import vlib

MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 45
SEED = 20261207
rng = random.Random(SEED)
mod = vlib.load_sieve()
c = vlib.Counter()
log = vlib.Log("T11_soak", SEED)


class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


_k32, _psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.wintypes.DWORD]


def rss_mb():
    """(working set, committed private memory) of this process in MB."""
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    _psapi.GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / 2**20, pmc.PagefileUsage / 2**20


def smi():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,power.draw,clocks.gr,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
    return out if len(out) == 5 else ["", "", "", "", ""]


SHAPES = [(None, None)] * 6 + [(12256, 768), (6128, 512), (3072, 256)]
SETTINGS = [dict()] * 6 + [dict(groups=1), dict(groups=8), dict(batch=7, large=5000, groups=3), dict(large=700, walk=0), dict(batch=1),
                           dict(t1=0, t2=0, walk=0), dict(t1=0, t2=10**9), dict(large=2000000), dict(batch=33, large=40000)]
path = os.path.join(vlib.RESULTS, "soak.csv")
f = open(path, "w", newline="")
w = csv.writer(f)
w.writerow(["iteration", "elapsed_s", "N", "configuration", "expected", "actual", "pass", "seconds", "process_rss_mb", "process_commit_mb",
            "torch_allocated_mb", "torch_reserved_mb", "gpu_used_mb", "temp_c", "power_w", "clock_mhz", "util_pct", "note"])
t0 = time.time()
it = errors = 0
while time.time() - t0 < MINUTES * 60:
    it += 1
    sw, th = rng.choice(SHAPES)
    kw = rng.choice(SETTINGS)
    top = 12.3 if sw is None and not kw else 10.5 if sw is None else 9.5
    n = int(10 ** rng.uniform(3, top))
    if kw.get("large", 10**9) <= 5000 or kw.get("batch", 1024) == 1:
        n = min(n, 3 * 10**9)
    cfg = ("default shape" if sw is None else f"seg_words={sw},threads={th}") + "," + ",".join(f"{k}={v}" for k, v in kw.items())
    note = ""
    if it % 40 == 0:                               # recoverable invalid input, then carry on
        for bad_n in (-5, 2.5, mod.MAX_N + 1):
            try:
                c.count(bad_n)
                errors += 1
                note = "invalid input NOT refused"
            except (TypeError, ValueError):
                note = note or "invalid input refused, continuing"
    t = time.time()
    try:
        got = c.count(n, sw, th, **kw)
    except Exception as e:
        got = f"{type(e).__name__}: {str(e)[:80]}"
    secs = time.time() - t
    exp = vlib.primecount_below(n)
    ok = log.check(n, exp, got, "primecount", cfg, wall=f"{secs:.3f}", run_index=it, note=note, write=False)
    if it % 25 == 0:                               # a fresh process as well
        m_n = min(n, 10**10)
        r = subprocess.run([sys.executable, vlib.SIEVE, str(m_n)], capture_output=True, text=True)
        m = re.search(r"primes=(\d+)", r.stdout)
        log.check(m_n, vlib.primecount_below(m_n), int(m.group(1)) if m else f"exit {r.returncode}", "primecount", "fresh process", run_index=it, write=False)
    rss, commit = rss_mb()
    w.writerow([it, f"{time.time() - t0:.1f}", n, cfg, exp, got, int(ok), f"{secs:.3f}", f"{rss:.0f}", f"{commit:.0f}",
                f"{torch.cuda.memory_allocated() / 2**20:.0f}", f"{torch.cuda.memory_reserved() / 2**20:.0f}"] + smi() + [note])
    f.flush()
    if it % 200 == 0:
        print(f"iteration {it}, {time.time() - t0:.0f} s, mismatches {log.bad}, rss {rss:.0f} MB, "
              f"torch reserved {torch.cuda.memory_reserved() / 2**20:.0f} MB", flush=True)
f.close()
rows = list(csv.DictReader(open(path)))
q = max(1, len(rows) // 4)


def med(xs):
    return sorted(xs)[len(xs) // 2]


def col(part, name):
    return [float(r[name] or 0) for r in part]


first, last = rows[:q], rows[-q:]
summary = (f"{it} iterations in {MINUTES:g} min. Process working set (median MB): first quarter {med(col(first, 'process_rss_mb')):.0f}, "
           f"last quarter {med(col(last, 'process_rss_mb')):.0f}, peak {max(col(rows, 'process_rss_mb')):.0f}. "
           f"Committed: first {med(col(first, 'process_commit_mb')):.0f}, last {med(col(last, 'process_commit_mb')):.0f}. "
           f"PyTorch reserved: peak {max(col(rows, 'torch_reserved_mb')):.0f} MB, at end {rows[-1]['torch_reserved_mb']} MB. "
           f"GPU memory in use: first quarter {med(col(first, 'gpu_used_mb')):.0f}, last quarter {med(col(last, 'gpu_used_mb')):.0f} MB. "
           f"Temperature max {max(col(rows, 'temp_c')):.0f} C. Invalid inputs wrongly accepted: {errors}.")
sys.exit(1 if log.done(summary) + errors else 0)
