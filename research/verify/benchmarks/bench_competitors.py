"""T13: other prime counters on the same machine, for the same question (primes below N).

Usage: python bench_competitors.py run <N> <primesieve_runs> <primecount_runs>
       python bench_competitors.py report

primesieve is a CPU sieve (same category as the GPU program: it crosses out composites).
primecount uses a combinatorial method that never enumerates the primes; it answers this one
question far faster than any sieve and is listed as a separate category.
Both are asked for pi(N - 1) = number of primes below N, with all CPU threads (their default).
Times: "wall" = start of the process to its exit, measured here; "reported" = what the program prints.
"""
import csv
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import vlib  # noqa: E402

KNOWN = {10**12: 37607912018, 10**13: 346065536839, 10**14: 3204941750802}
OUT = os.path.join(vlib.RESULTS, "competitor_runs.csv")
FIELDS = ["program", "N", "run_index", "wall_seconds", "reported_seconds", "count", "correct", "started"]


def run(n, n_sieve, n_count):
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    jobs = [("primesieve 12.18", [vlib.PRIMESIEVE, str(n - 1), "--quiet", "--time"], n_sieve),
            ("primecount 9.1", [vlib.PRIMECOUNT, str(n - 1), "--time"], n_count)]
    for name, cmd, reps in jobs:
        for i in range(reps):
            started = time.strftime("%Y-%m-%d %H:%M:%S")
            t = time.perf_counter()
            out = subprocess.run(cmd, capture_output=True, text=True).stdout
            wall = time.perf_counter() - t
            secs = re.search(r"Seconds: ([0-9.]+)", out)
            nums = [ln.strip().replace(",", "") for ln in out.splitlines() if ln.strip().replace(",", "").isdigit()]
            count = int(nums[-1]) if nums else -1
            w.writerow(dict(program=name, N=str(n), run_index=i, wall_seconds=f"{wall:.4f}", reported_seconds=secs.group(1) if secs else "",
                            count=str(count), correct=int(count == KNOWN[n]), started=started))
            f.flush()
            print(f"{name} N={n} run {i}: wall {wall:.3f} s, reported {secs.group(1) if secs else '?'} s, count {'ok' if count == KNOWN[n] else 'WRONG'}", flush=True)
    f.close()


def stats(v):
    v = sorted(v)
    q = statistics.quantiles(v, n=4, method="inclusive") if len(v) > 1 else [v[0]] * 3
    return f"{statistics.median(v):.3f} | {v[0]:.3f} | {v[-1]:.3f} | {q[2] - q[0]:.3f} | {len(v)}"


def report():
    rev = vlib.revision()
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    gpu = [r for r in csv.DictReader(open(os.path.join(vlib.RESULTS, "benchmark_runs.csv"), encoding="utf-8")) if r["revision"] == rev]
    md = ["# Same-machine comparison", "",
          "All programs ran on the same PC (see hardware.json) and answered the same question: how many primes are below N.",
          "Every count in this table was checked against the published value.", "",
          "| N | Program | Kind | Clock | median s | min s | max s | IQR s | runs |", "|---|---|---|---|---|---|---|---|---|"]
    for n in sorted(KNOWN):
        e = len(str(n)) - 1
        for mode, clock, label in (("cold", "end_to_end", "process start to exit"), ("cold", "printed", "counting call, as printed"),
                                   ("warm", "wall", "counting call, warm process"), ("event", "gpu_events", "GPU kernels only")):
            v = [float(r["seconds"]) for r in gpu if int(r["N"]) == n and r["mode"] == mode and r["clock"] == clock]
            if v:
                md.append(f"| 10^{e} | gpu_sieve5.py (RTX 3070 Ti) | GPU sieve | {label} | {stats(v)} |")
        for prog, kind in (("primesieve 12.18", "CPU sieve, 16 threads"), ("primecount 9.1", "combinatorial count")):
            sel = [r for r in rows if r["program"] == prog and int(r["N"]) == n]
            if sel:
                md.append(f"| 10^{e} | {prog} (i9-11900K) | {kind} | process start to exit | {stats([float(r['wall_seconds']) for r in sel])} |")
                rep = [float(r["reported_seconds"]) for r in sel if r["reported_seconds"]]
                if rep:
                    md.append(f"| 10^{e} | {prog} (i9-11900K) | {kind} | as printed by the program | {stats(rep)} |")
    wrong = [r for r in rows if r["correct"] != "1"] + [r for r in gpu if r["correct"] != "1"]
    md += ["", f"Runs with a wrong count: {len(wrong)}.", ""]
    import bench_cudasieve
    cs = bench_cudasieve.table()
    if cs:
        note = os.path.join(vlib.VERIFY, "cudasieve", "COMPARISON_NOTES.md")
        md += ["## CUDASieve, another GPU sieve, on the same card", ""]
        if os.path.exists(note):
            # The notes without their own title, with headings one level down.
            body = re.sub(r"\A# [^\n]*\n+", "", open(note, encoding="utf-8").read().strip())
            md += [re.sub(r"(?m)^## ", "### ", body), ""]
        md += cs + [""]
    md += ["## Programs not run", ""]
    if not cs:
        md.append("- CUDASieve was not built. It needs NVIDIA's CUDA compiler and a C++ build environment, which are not installed on this PC.")
    md += ["- LingSieve was not run. It is distributed as an executable only, which was not downloaded or executed in this work.",
           "- Comparisons with published timings from other machines are left out, because timings from different hardware are not comparable.", ""]
    open(os.path.join(vlib.RESULTS, "competitors.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md))
    print("\n".join(md))


if sys.argv[1] == "run":
    run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
else:
    report()
