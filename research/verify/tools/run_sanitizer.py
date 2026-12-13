"""T07: run gpu_sieve5.py under NVIDIA compute-sanitizer (memcheck, racecheck, initcheck, synccheck).

Usage: python run_sanitizer.py [calibrate|all] [tool ...]

Every workload is the unmodified release program started through its command line. The workloads
are kept small enough that no single kernel launch comes near two seconds under the sanitizer
(Windows resets a GPU whose launch runs longer than that). Between them they execute every kernel and every code
path: all four medium-prime item types, the pattern stamp with 1, 4 and 8 groups, the bucket
kernels over many batches, bucket primes larger than a chunk, and the tail masks.

A run passes only if (a) the sanitizer reports zero errors/hazards, (b) the program exits with
code 0 and (c) the printed count equals primecount's.

What this does not cover: the sanitizer checks the executions it sees, so it says nothing about
inputs that were not run. racecheck in particular only saw small bounds and small batches.
"""
import os
import re
import subprocess
import sys
import time

import vlib

# Windows cannot start a program whose full path is longer than 260 characters. If the project sits in a
# deep folder, point SANITIZER_DIR at a short path (for example a directory junction) to the same folder.
SAN_DIR = os.environ.get("SANITIZER_DIR") or os.path.join(
    vlib.ROOT, "sanitizer_dl", "cuda_sanitizer_api-windows-x86_64-12.8.93-archive", "compute-sanitizer")
SAN = os.path.join(SAN_DIR, "compute-sanitizer.exe")
LOGS = os.path.join(vlib.VERIFY, "sanitizer_logs")
TOOLS = ["memcheck", "racecheck", "initcheck", "synccheck"]

# name, N, extra arguments, (N, extra arguments) for racecheck or None, what it exercises.
# racecheck is by far the slowest tool (about 0.1-0.25 s per default-size chunk here), so it gets the same
# code paths at smaller bounds and with small batches, to keep every single launch well under two seconds.
WORKLOADS = [
    ("default_paths", 2 * 10**9, [], (2 * 10**8, ["--batch", "4"]),
     "default settings: quad and runs items (and walk items at the larger bound), 4 pattern groups"),
    ("shared_items", 10**9, ["--t1", "1000000000"], (10**8, ["--t1", "1000000000", "--batch", "4"]),
     "every medium prime as a one-prime-per-warp item"),
    ("runs_only", 10**9, ["--t1", "0", "--t2", "0", "--walk", "1000000000"], (10**8, ["--t1", "0", "--t2", "0", "--walk", "1000000000", "--batch", "4"]),
     "every medium prime as a runs item"),
    ("walk_only", 10**9, ["--t1", "0", "--t2", "0", "--walk", "0"], (10**8, ["--t1", "0", "--t2", "0", "--walk", "0", "--batch", "4"]),
     "every medium prime as a walk item"),
    ("groups_1", 5 * 10**8, ["--groups", "1"], (10**8, ["--groups", "1", "--batch", "4"]), "one pattern group"),
    ("groups_8", 5 * 10**8, ["--groups", "8"], (10**8, ["--groups", "8", "--batch", "4"]), "eight pattern groups"),
    ("buckets_small_chunk", 3 * 10**8, ["--seg-words", "3072", "--threads", "256", "--large", "700", "--walk", "0", "--batch", "64"],
     (3 * 10**7, ["--seg-words", "3072", "--threads", "256", "--large", "700", "--walk", "0", "--batch", "8"]),
     "bucket kernels over several batches with a small chunk, bucket primes from 700"),
    ("buckets_default_chunk", 2 * 10**10, ["--large", "100000", "--batch", "256"], (2 * 10**8, ["--large", "5000", "--batch", "4"]),
     "bucket kernels at the default chunk size with a lowered cut-off"),
    ("primes_beyond_chunk", 10**9, ["--seg-words", "64", "--threads", "64"], (5 * 10**7, ["--seg-words", "64", "--threads", "64", "--batch", "64"]),
     "tiny chunk (7,680 numbers): bucket primes larger than a chunk, many batches"),
    ("odd_tail", 1_000_000_007, ["--seg-words", "1001", "--threads", "96", "--batch", "100"],
     (30_000_007, ["--seg-words", "1001", "--threads", "96", "--batch", "16"]),
     "chunk size not a multiple of the thread count; bound inside a chunk; partial last batch"),
    ("default_1e12", 10**12, [], None, "unchanged default run with its real bucket primes (686,341 to 10^6), full batches of 1,024 chunks"),
]
CALIBRATE = [("default_paths", 2 * 10**9, [], (6 * 10**7, ["--batch", "4"]), "")]


def run(tool, name, n, extra, timeout=3600):
    env = dict(os.environ)
    env["PATH"] = SAN_DIR + os.pathsep + env["PATH"]
    cmd = [SAN, "--tool", tool, "--error-exitcode", "1", sys.executable, vlib.SIEVE, str(n)] + extra
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
        out, code = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        out, code = (e.stdout or b"").decode(errors="replace") + "\nTIMEOUT", -999
    secs = time.time() - t0
    with open(os.path.join(LOGS, f"{tool}_{name}.log"), "w", encoding="utf-8") as f:
        f.write("command: " + " ".join(cmd[1:5] + ["python", "gpu_sieve5.py", str(n)] + extra) + "\n")
        f.write(f"revision: {vlib.revision()}\nexit code: {code}\nwall seconds: {secs:.1f}\n\n" + out)
    m = re.search(r"primes=(\d+)", out)
    count = int(m.group(1)) if m else None
    s = re.search(r"ERROR SUMMARY: (\d+) error", out)
    h = re.search(r"RACECHECK SUMMARY: (\d+) hazards displayed \((\d+) errors?, (\d+) warnings?\)", out)
    if tool == "racecheck":
        findings = None if not h else int(h.group(1)) + int(h.group(2)) + int(h.group(3))
    else:
        findings = None if not s else int(s.group(1))
    return count, findings, code, secs


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    tools = sys.argv[2:] or TOOLS
    os.makedirs(LOGS, exist_ok=True)
    work = CALIBRATE if mode == "calibrate" else WORKLOADS
    log = vlib.Log("T07_sanitizer" if mode == "all" else "T07_calibration")
    for name, n0, extra0, race, what in work:
        for tool in tools:
            if tool == "racecheck":
                if race is None:
                    print(f"{tool:10s} {name:22s} not run under racecheck (too slow at this size; the same kernels run in the smaller workloads)", flush=True)
                    continue
                n, extra = race
            else:
                n, extra = n0, extra0
            want = vlib.primecount_below(n)
            count, findings, code, secs = run(tool, name, n, extra)
            got = f"count={count} findings={findings} exit={code}"
            log.check(n, f"count={want} findings=0 exit=0", got, f"primecount + compute-sanitizer {tool}",
                      configuration=" ".join(extra) or "default", wall=f"{secs:.1f}", note=f"{tool}: {name}: {what}")
            print(f"{tool:10s} {name:22s} N={n} {got}  {secs:6.1f} s", flush=True)
    sys.exit(1 if log.done(f"{len(work)} workloads x {len(tools)} tools.") else 0)


main()
