"""A/B speed comparison of two versions of the program in one process, runs interleaved.

Usage: python ab_speed.py <a.py> <b.py> <N> <rounds> [label_a label_b]
Each round times count_primes(N) once for A and once for B (order alternates from round to round),
after one warm-up call each. The time is the counting call alone, as the program prints it. Both
counts must agree. Prints every time, then min / median / max per version and the ratio of medians.
Run with nothing else using the GPU or the CPU.
"""
import hashlib
import importlib.util
import statistics
import sys
import time


def load(path):
    spec = importlib.util.spec_from_file_location("m" + hashlib.md5(path.encode()).hexdigest(), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main():
    pa, pb, n, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    la, lb = (sys.argv[5], sys.argv[6]) if len(sys.argv) > 6 else ("A", "B")
    (ma, ra), (mb, rb) = load(pa), load(pb)
    ga, gb = ma.Gpu(), mb.Gpu()
    warm = min(n, 10**12)
    ma.count_primes(ga, warm)
    mb.count_primes(gb, warm)
    times = {la: [], lb: []}
    counts = set()
    for i in range(rounds):
        order = [(la, ma, ga), (lb, mb, gb)]
        if i % 2:
            order.reverse()
        for label, m, g in order:
            t = time.perf_counter()
            counts.add(m.count_primes(g, n))
            times[label].append(time.perf_counter() - t)
            print(f"round {i} {label} {times[label][-1]:.4f} s", flush=True)
    assert len(counts) == 1, f"the two versions disagree: {counts}"
    print(f"N={n} count={counts.pop()} rounds={rounds}")
    for label, rev in ((la, ra), (lb, rb)):
        t = times[label]
        print(f"{label} (file {rev}): min {min(t):.4f}  median {statistics.median(t):.4f}  max {max(t):.4f} s")
    print(f"median {lb} / median {la} = {statistics.median(times[lb]) / statistics.median(times[la]):.4f}")


main()
