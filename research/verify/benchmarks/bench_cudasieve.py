"""T13 addition: CUDASieve (another GPU sieve) on the same PC.

CUDASieve is built unmodified in a Linux container (see ../cudasieve/Dockerfile) and reaches the GPU through
Docker Desktop's WSL2 layer; gpu_sieve5.py runs natively on Windows.  That difference is part of the result.

Usage: python bench_cudasieve.py verify                     counts only, checked against primecount
       python bench_cudasieve.py time <N> <cli_runs> <api_runs>
       python bench_cudasieve.py ours <N> <runs>            gpu_sieve5.py in the same session, for reference
       python bench_cudasieve.py report

CUDASieve counts the primes in [bottom, top], both ends included; the expected value used here is
pi(top) - pi(bottom - 1) from primecount.  For timing, N is not prime, so "primes up to N" and
"primes below N" (what gpu_sieve5.py counts) are the same number.

CUDASieve's command line is run with -s (silent).  Without -s it draws a progress line by spinning on a
counter the GPU updates; in this container that loop never ends (observed: stuck at 99 %), so the
non-silent mode, and the sieve time it would print, are not available here.

Clocks: "cli"  = wall clock around the cudasieve process, measured inside the container
                 (process start, CUDA start-up, the count, exit; starting the container is not included).
        "api"  = wall clock around one CudaSieve::countPrimes(top) call in an already-started process
                 (cudasieve/bench_api.cu); the call still builds its list of sieving primes and allocates.
"""
import csv
import os
import random
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import vlib  # noqa: E402

IMAGE = "cudasieve-bench:53433f4"
WORK = os.path.join(vlib.VERIFY, "cudasieve")
RUNS = os.path.join(vlib.RESULTS, "cudasieve_runs.csv")
CHECKS = os.path.join(vlib.RESULTS, "cudasieve_verify.csv")
RUN_FIELDS = ["program", "clock", "N", "run_index", "seconds", "count", "correct", "gpu_clock_mhz", "temp_c", "util_pct", "started"]
CHECK_FIELDS = ["bottom", "top", "expected", "actual", "pass", "seconds", "exit_code", "note"]
SEED = 20261207

PRELUDE = r"""#!/bin/bash
cd /opt/cudasieve
cli() {
  local t0=$EPOCHREALTIME
  timeout "$LIMIT" ./cudasieve "$@" -s > /tmp/out.txt 2>&1
  local code=$?
  local t1=$EPOCHREALTIME
  echo "CLI|$*|$(tr '\n\r\t|' '    ' < /tmp/out.txt)|$(awk "BEGIN{printf \"%.4f\", $t1-$t0}")|$code"
}
build_api() {
  # Same compiler flags as the makefile's own "samples" rule, with the GPU type set for this card.
  /opt/cuda/bin/nvcc -ccbin g++ -std=c++14 -arch=compute_86 -code=sm_86 --ptxas-options=-dlcm=cs -lineinfo \
    -lm -lstdc++ -I ./include/ -I ./src/ -I /opt/cuda/include/ -L ./ -lcudasieve /work/bench_api.cu -o /tmp/bench_api \
    > /tmp/build_api.log 2>&1 || { echo "BUILDFAIL|$(tr '\n|' '  ' < /tmp/build_api.log)"; exit 3; }
}
"""


def container(body, limit):
    """Run a job script in the container; return its output lines."""
    path = os.path.join(WORK, "_job.sh")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(PRELUDE + f"LIMIT={limit}\n" + body + "\n")
    r = subprocess.run(["docker", "run", "--rm", "--gpus", "all", "-v", f"{WORK}:/work:ro", IMAGE, "bash", "/work/_job.sh"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"container exit code {r.returncode}: {r.stderr.strip()[-400:]}", flush=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    # Keep every raw line (arguments, the program's full output, seconds, exit code), so a failed run can be examined later.
    with open(os.path.join(vlib.RESULTS, "cudasieve_raw_lines.log"), "a", encoding="utf-8") as f:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"--- container finished {stamp}, exit code {r.returncode}\n" + "".join(ln + "\n" for ln in lines))
        if r.stderr.strip():
            f.write("stderr: " + r.stderr.strip()[-2000:] + "\n")
    return lines


def smi():
    out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.gr,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(", ")
    return out if len(out) == 3 else [""] * 3


def expected(bottom, top):
    return vlib.primecount_below(top + 1) - vlib.primecount_below(bottom)


def verify():
    rng = random.Random(SEED)
    cases = [(0, t, "small") for t in (1000, 10**4, 10**5, 10**6, 10**7, 10**8, 10**9, 10**10, 10**11)]
    cases += [(0, t, "three neighbouring tops") for t in (1000000006, 1000000007, 1000000008, 99999999976, 99999999977, 99999999978)]
    # 2^40 is where CUDASieve switches from its small sieve to its large one.
    cases += [(0, 2**40 + d, "around 2^40") for d in (-2, -1, 0, 1, 2, 2**20, 2**25 + 12345)]
    cases += [(0, rng.randrange(10**9, 10**12), "random top") for _ in range(8)]
    for _ in range(8):
        b = rng.randrange(10**6, 10**12)
        cases.append((b, b + rng.randrange(10**6, 10**10), "random range"))
    for _ in range(4):
        b = rng.randrange(2**40, 10**13)
        cases.append((b, b + rng.randrange(10**8, 10**10), "random range above 2^40"))
    cases += [(0, 10**12, "10^12")]
    body = "\n".join(f"cli {'-b ' + str(b) + ' ' if b else ''}-t {t}" for b, t, _ in cases)
    lines = container(body, 600)
    got = [ln.split("|") for ln in lines if ln.startswith("CLI|")]
    bad = 0
    with open(CHECKS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CHECK_FIELDS)
        w.writeheader()
        for i, (b, t, note) in enumerate(cases):
            want = expected(b, t)
            if i < len(got):
                _, _, out, secs, code = got[i]
                actual = int(out.strip()) if out.strip().isdigit() else -1
                extra = "" if actual >= 0 else " output: " + out.strip()[:120]
            else:
                actual, secs, code, extra = -1, "", "", " no output line"
            ok = actual == want
            bad += not ok
            w.writerow(dict(bottom=b, top=t, expected=want, actual=actual, **{"pass": int(ok)}, seconds=secs, exit_code=code, note=note + extra))
            print(f"[{b}, {t}] {note}: expected {want}, got {actual} {'ok' if ok else 'MISMATCH'} ({secs} s, exit {code}){extra}", flush=True)
    print(f"\n{len(cases)} cases, {bad} mismatches -> {CHECKS}")
    return bad


def open_runs():
    new = not os.path.exists(RUNS)
    f = open(RUNS, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
    if new:
        w.writeheader()
    return f, w


def put(f, w, program, clock, n, i, secs, count, want):
    clk, temp, util = smi()
    w.writerow(dict(program=program, clock=clock, N=str(n), run_index=i, seconds=f"{secs:.4f}", count=str(count), correct=int(count == want),
                    gpu_clock_mhz=clk, temp_c=temp, util_pct=util, started=time.strftime("%Y-%m-%d %H:%M:%S")))
    f.flush()
    print(f"{program} {clock} N={n} run {i}: {secs:.4f} s  count {'ok' if count == want else 'WRONG ' + str(count)}", flush=True)


def timing(n, cli_runs, api_runs):
    want = expected(0, n)
    print("GPU before:", vlib.gpu_state(), flush=True)
    f, w = open_runs()
    limit = 3600
    # One container per clock, so the runs of one clock follow each other directly.
    if cli_runs:
        lines = container("\n".join([f"cli -t {n}"] * cli_runs), limit)
        for i, ln in enumerate(x for x in lines if x.startswith("CLI|")):
            _, _, out, secs, code = ln.split("|")
            put(f, w, "CUDASieve", "cli", n, i, float(secs), int(out.strip()) if out.strip().isdigit() else -1, want)
    if api_runs:
        lines = container(f"build_api\ntimeout {limit} /tmp/bench_api {n} {api_runs}", limit)
        for ln in lines:
            if ln.startswith("BUILDFAIL"):
                print(ln, flush=True)
        for i, ln in enumerate(x for x in lines if x.startswith("API|")):
            _, _, count, secs = ln.split("|")
            put(f, w, "CUDASieve", "api", n, i, float(secs), int(count), want)
    f.close()


def ours(n, runs):
    want = expected(0, n)
    print("GPU before:", vlib.gpu_state(), flush=True)
    f, w = open_runs()
    for i in range(runs):
        t = time.perf_counter()
        r = subprocess.run([sys.executable, vlib.SIEVE, str(n)], capture_output=True, text=True)
        wall = time.perf_counter() - t
        m = re.search(r"primes=(\d+) time=([0-9.]+)s", r.stdout)
        count = int(m.group(1)) if m and r.returncode == 0 else -1
        put(f, w, "gpu_sieve5.py", "end_to_end", n, i, wall, count, want)
        put(f, w, "gpu_sieve5.py", "printed", n, i, float(m.group(2)) if m else -1.0, count, want)
    f.close()


def load(n):
    """One CLI run while sampling the GPU every 2 s: is the card fully engaged (clock, power, utilisation)?"""
    with open(os.path.join(WORK, "_job.sh"), "w", encoding="utf-8", newline="\n") as f:
        f.write(PRELUDE + f"LIMIT=3600\ncli -t {n}\n")
    p = subprocess.Popen(["docker", "run", "--rm", "--gpus", "all", "-v", f"{WORK}:/work:ro", IMAGE, "bash", "/work/_job.sh"],
                         stdout=subprocess.PIPE, text=True)
    q = "clocks.gr,power.draw,utilization.gpu,temperature.gpu,memory.used"
    print(q)
    while p.poll() is None:
        print(subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), flush=True)
        time.sleep(2)
    print(p.stdout.read().strip())


def flags(n, runs):
    """Does the makefile's extra ptxas option or -lineinfo change the speed?  Rebuild without them in a throw-away
    container and time both builds at N.  The image itself is not changed."""
    body = f"""
for i in $(seq {runs}); do cli -t {n}; done
echo "REBUILD"
make clean > /dev/null 2>&1
make obj/ > /dev/null 2>&1
make GPU_ARCH=compute_86 GPU_CODE=sm_86 NVCC_FLAGS="-ccbin g++ -std=c++14 -arch=compute_86 -code=sm_86" > /tmp/rebuild.log 2>&1 || {{ echo "BUILDFAIL|$(tail -n 5 /tmp/rebuild.log | tr '\\n|' '  ')"; exit 3; }}
for i in $(seq {runs}); do cli -t {n}; done
"""
    for ln in container(body, 600):
        print(ln, flush=True)


def stats(v):
    v = sorted(v)
    q = statistics.quantiles(v, n=4, method="inclusive") if len(v) > 1 else [v[0]] * 3
    return f"{statistics.median(v):.3f} | {v[0]:.3f} | {v[-1]:.3f} | {q[2] - q[0]:.3f} | {len(v)}"


LABEL = {("CUDASieve", "cli"): "process start to exit (inside the container)",
         ("CUDASieve", "api"): "one countPrimes(top) call, started process",
         ("gpu_sieve5.py", "end_to_end"): "process start to exit",
         ("gpu_sieve5.py", "printed"): "counting call, as printed"}


def table():
    """Markdown lines for the report; also used by bench_competitors.py."""
    if not os.path.exists(RUNS):
        return []
    rows = list(csv.DictReader(open(RUNS, encoding="utf-8")))
    md = ["| N | Program | Where it ran | Clock | median s | min s | max s | IQR s | runs |", "|---|---|---|---|---|---|---|---|---|"]
    for n in sorted({int(r["N"]) for r in rows}):
        e = len(str(n)) - 1
        for (prog, clock), label in LABEL.items():
            # Only runs that returned the right count enter the statistics; wrong ones are listed below the table.
            v = [float(r["seconds"]) for r in rows if int(r["N"]) == n and r["program"] == prog and r["clock"] == clock and r["correct"] == "1"]
            if v:
                where = "Linux container (Docker, WSL2)" if prog == "CUDASieve" else "Windows, same session"
                md.append(f"| 10^{e} | {prog} | {where} | {label} | {stats(v)} |")
    wrong = [r for r in rows if r["correct"] != "1"]
    md += ["", f"Runs with a wrong count (not in the statistics above): {len(wrong)} of {len(rows)} rows."]
    for r in wrong:
        e = len(r["N"]) - 1
        md.append(f"- {r['program']}, {LABEL[(r['program'], r['clock'])]}, 10^{e}: returned {r['count']} after {r['seconds']} s (logged {r['started']}).")
    return md


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "verify":
        raise SystemExit(1 if verify() else 0)
    elif mode == "time":
        timing(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "ours":
        ours(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "load":
        load(int(sys.argv[2]))
    elif mode == "flags":
        flags(int(sys.argv[2]), int(sys.argv[3]))
    else:
        print("\n".join(table()))
