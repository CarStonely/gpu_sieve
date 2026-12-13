"""Collect every test's outcome for the frozen release into results/test_summary.json and TEST_SUMMARY.md.

Usage: python make_summary.py
Sources: the summary line each test appends to results/<test_id>.txt (revision, comparisons, mismatches),
the raw results (one row per logged comparison, in results/raw_results.csv.xz and, for runs made
since, results/raw_results.csv; checked here for damage), and the benchmark,
competitor and soak files if they exist. Only lines of the current release revision count as release
evidence; runs on earlier revisions are listed separately and labelled as such.
"""
import csv
import glob
import json
import os
import re
import time

import vlib

LINE = re.compile(r"^(\S+ \S+) (\S+): revision ([0-9a-f]{16}), (\d+) comparisons, (\d+) mismatches, (\d+) s\.\s*(.*)$")
TITLES = {
    "T01_known_counts": "T01 known values of pi(10^k), fresh processes",
    "T02_small_prefixes": "T02 every bound 0..20,000 (and 0..10,000 for three other chunk sizes)",
    "T03_randomized": "T03 seeded random bounds against independent references",
    "T04_boundaries": "T04 bounds around every structural boundary",
    "T05_bitmap_oracle": "T05 bit-for-bit comparison of the GPU bitmap with a CPU sieve",
    "T05b_window": "T05 (high range) windowed bitmap and count checks from 10^14 to 10^15",
    "T06_config_invariance": "T06 same answer for every legal chunk size, thread count and setting",
    "T07_sanitizer": "T07 compute-sanitizer: memcheck, racecheck, initcheck, synccheck",
    "T07_calibration": "T07 sanitizer, sizing run (one workload, four tools)",
    "T08_components": "T08 component tests (wheel, division, patterns, start positions, loop bounds, dispatch, buckets)",
    "T09_input_bounds": "T09 exact parsing, refusals, supported range",
    "T10_determinism": "T10 identical results and bitmaps from run to run",
    "T11_soak": "T11 soak run with resource monitoring",
    "T16_residue_classes": "T16 primes per residue class modulo 120 against an independent CPU sieve",
    "T17_lifecycle": "T17 creating and releasing the compiled kernels repeatedly, including error paths",
    "NC_negative_controls": "Negative controls: deliberately broken kernels must be caught",
}


def main():
    rev = vlib.revision()
    tests, earlier = {}, {}
    for path in sorted(glob.glob(os.path.join(vlib.RESULTS, "*.txt"))):
        for ln in open(path, encoding="utf-8"):
            m = LINE.match(ln.rstrip("\n"))
            if not m:
                continue
            when, tid, r, n, bad, secs, extra = m.groups()
            d = tests if r == rev else earlier
            e = d.setdefault(tid, dict(title=TITLES.get(tid, tid), comparisons=0, mismatches=0, seconds=0, runs=[]))
            e["comparisons"] += int(n)
            e["mismatches"] += int(bad)
            e["seconds"] += int(secs)
            e["runs"].append(dict(when=when, revision=r, comparisons=int(n), mismatches=int(bad), seconds=int(secs), note=extra))
    for e in tests.values():
        e["status"] = "pass" if e["mismatches"] == 0 and e["comparisons"] > 0 else "FAIL"

    # Integrity of the raw file: every row has 12 fields; count rows and failures per revision and test.
    raw = {}
    damaged = 0
    for row in vlib.raw_rows():
        if len(row) != 12:
            damaged += 1
            continue
        if row[0] == "revision":
            continue
        k = raw.setdefault(row[0], {}).setdefault(row[1], [0, 0])
        k[0] += 1
        k[1] += row[7] != "1"

    out = dict(program="gpu_sieve5.py", release_revision=rev, generated=time.strftime("%Y-%m-%d %H:%M:%S"),
               contract="count_primes(gpu, N) = number of primes p with p < N, for 0 <= N <= 10^15",
               tests=tests, runs_on_earlier_revisions=earlier,
               raw_results=dict(file="results/raw_results.csv.xz (and results/raw_results.csv for later runs)", damaged_rows=damaged,
                                rows_and_failed_rows_by_revision={r: {t: dict(rows=v[0], failed=v[1]) for t, v in d.items()} for r, d in raw.items()}))
    for name in ("benchmark_summary.md", "competitors.md", "T11_soak_summary.txt", "hardware.json"):
        p = os.path.join(vlib.RESULTS, name)
        if os.path.exists(p):
            out.setdefault("other_result_files", []).append("results/" + name)
    json.dump(out, open(os.path.join(vlib.RESULTS, "test_summary.json"), "w", encoding="utf-8"), indent=2)

    md = [f"# Test summary for release {rev}", "",
          "| Test | Comparisons | Mismatches | Status |", "|---|---|---|---|"]
    for tid in sorted(tests):
        e = tests[tid]
        md.append(f"| {e['title']} | {e['comparisons']:,} | {e['mismatches']} | {e['status']} |")
    # Hand-written notes about runs that need an explanation (results/<name>_note.txt) are quoted in full.
    for path in sorted(glob.glob(os.path.join(vlib.RESULTS, "*_note.txt"))):
        md += ["", f"Note from results/{os.path.basename(path)}:", "", "```", open(path, encoding="utf-8").read().rstrip("\n"), "```"]
    md += ["", "Runs on earlier revisions (kept for the record, not counted above):", ""]
    for tid in sorted(earlier):
        e = earlier[tid]
        md.append(f"- {e['title']}: {e['comparisons']:,} comparisons, {e['mismatches']} mismatches, revisions {sorted({r['revision'] for r in e['runs']})}")
    md += ["", "The one mismatch among the earlier negative-control runs was an error in the test and did not involve the program. "
               "The control fed the division routine a deliberately wrong reciprocal but only tried inputs below 2^28, where the "
               "routine's correction step still repairs the result, so nothing was reported. The control was widened to all 2^32 "
               "inputs and then reported 2,770,738,300 wrong results, as it should. The first, failed attempt is kept in the log.",
           "", "Earlier revisions: 76067142da67bc0b is the previous release, before the style clean-up of December 2026 "
               "(results/cleanup_notes.md says what changed; results/cleanup.diff is the full difference). "
               "9668b7acd637c69a is the program before that release's own clean-up of comments and error messages; "
               "its compiled GPU code is byte-identical to that of 76067142da67bc0b (results/release_cubin_identity.txt, "
               "results/release_edit.diff).",
           "", f"Raw rows damaged: {damaged}.", ""]
    open(os.path.join(vlib.RESULTS, "TEST_SUMMARY.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md))
    print("\n".join(md))


main()
