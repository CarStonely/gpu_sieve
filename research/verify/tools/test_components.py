"""T08: component-level tests. Each section checks one building block against an independent,
exact computation (Python integers or plain numpy), and prints one line. Sections:

  C1 wheel constants and the wheel-bit formula        C5 loop trip bounds (walk, bucket count, bucket scatter)
  C2 reciprocal division (div_inv, mod_inv)           C6 work-item dispatch (build_items)
  C3 pre-sieve pattern tables                         C7 bucket count / scan / scatter / next state
  C4 starting positions (setup)

Usage: python test_components.py [C1 C2 ...]   (default: all)
"""
import math
import random
import re
import sys
import numpy as np
import sympy
import torch
import unitgpu
import vlib

SEED = 20261207
rng = random.Random(SEED)
nrng = np.random.default_rng(SEED)
mod = vlib.load_sieve()
log = vlib.Log("T08_components", SEED)
R30 = [r for r in range(30) if math.gcd(r, 30) == 1]            # 1, 7, 11, 13, 17, 19, 23, 29 (computed, not imported)
SPAN = mod.SEG_WORDS * 32 // 8 * 30


def result(name, bad, detail):
    log.check(name, 0, int(bad), "exact arithmetic", note=detail)
    print(f"{name}: {'ok' if not bad else 'FAILED (' + str(bad) + ')'} - {detail}", flush=True)


# ------------------------------------------------------------------------------------------ C1
def c1():
    src = mod.KERNEL
    wheel = int(re.search(r"#define WHEEL (0x[0-9A-Fa-f]+)ULL", src).group(1), 16)
    gaps = int(re.search(r"#define GAPS\s+(0x[0-9A-Fa-f]+)u", src).group(1), 16)
    tab = [int(x) for x in re.search(r"WALK_TAB\[30\] = \{([^}]*)\}", src).group(1).split(",")]
    bad = 0
    bad += [(wheel >> (8 * k)) & 0xFF for k in range(8)] != R30
    bad += [(gaps >> (4 * k)) & 15 for k in range(8)] != [(R30[(k + 1) % 8] - R30[k]) % 30 for k in range(8)]
    bad += list(mod.WHEEL) != R30
    for m in range(30):                                  # WALK_TAB: distance to the next coprime residue >= m, and its index
        nxt = next(r for r in R30 if r >= m)
        bad += tab[m] != ((nxt - m) | ((4 * R30.index(nxt)) << 3))
    bad += len(tab) != 30 or any(math.gcd(m + (tab[m] & 7), 30) != 1 for m in range(30))
    # The wheel-bit formula floor(4 * x / 15) for x = n - lo: a bijection between the numbers coprime to 30
    # in [lo, lo + 30 * B) and the bit indices 0 .. 8 * B - 1, in increasing order (checked for B = 4096 blocks).
    B = 4096
    xs = [30 * b + r for b in range(B) for r in R30]
    bad += [(4 * x) // 15 for x in xs] != list(range(8 * B))
    # A step of 30 * p numbers is exactly 8 * p bits, and one of p * gap numbers lands on a coprime residue again.
    bad += any((4 * (x + 30 * 7)) // 15 != (4 * x) // 15 + 8 * 7 for x in xs[:2000])
    result("C1 wheel", bad, f"WHEEL, GAPS, WALK_TAB match independent tables; 4x/15 is a bijection on {8 * B} bits")


# ------------------------------------------------------------------------------------------ C2
def c2(ug):
    bad = 0
    # (a) Host emulation of the kernel arithmetic, exhaustive over a small domain: all p in 2..2000, all x in 0..65535.
    x = np.arange(65536, dtype=np.uint64)
    for p in range(2, 2001):
        inv = (1 << 32) // p
        q = (x * np.uint64(inv)) >> np.uint64(32)
        q = np.where(x - q * np.uint64(p) >= p, q + 1, q)
        bad += int(np.count_nonzero(q != x // np.uint64(p)))
    # (b) The real device functions on boundary cases: x = q*p - 1, q*p, q*p + 1 for random q, and the extremes of x.
    ps = [2, 3, 7, 53, 599, 601, 19997, 20011, 686267, 686339, 3_700_000, 8008, 8 * 97 * 101 * 103, 2**16, 2**20, 2**31 - 1, 2**31]
    ps += [int(sympy.prime(rng.randrange(16, 262144))) for _ in range(300)]
    X, P = [], []
    for p in ps:
        for _ in range(200):
            q = rng.randrange(0, 2**32 // p + 1)
            for d in (-1, 0, 1):
                v = q * p + d
                if 0 <= v < 2**32:
                    X.append(v); P.append(p)
        for v in (0, 1, p - 1, p, p + 1, 2**32 - 1, 2**32 - 2, 2**31, 2**31 - 1):
            if 0 <= v < 2**32:
                X.append(v); P.append(p)
    # (c) One million random (x, p) pairs: p a random integer from 2 to 2^31, x any 32-bit value.
    X += nrng.integers(0, 2**32, 10**6, dtype=np.uint64).tolist()
    P += nrng.integers(2, 2**31 + 1, 10**6, dtype=np.uint64).tolist()
    X, P = np.array(X, dtype=np.uint64), np.array(P, dtype=np.uint64)
    inv = (np.uint64(1 << 32) // P)
    n = len(X)
    dx, dp, di = unitgpu.dev(X, np.uint32), unitgpu.dev(P, np.uint32), unitgpu.dev(inv, np.uint32)
    dq, dr = torch.zeros(n, dtype=torch.int32, device="cuda"), torch.zeros(n, dtype=torch.int32, device="cuda")
    ug.launch("t_divmod", -(-n // 256), 256, [unitgpu.ptr(dx), unitgpu.ptr(dp), unitgpu.ptr(di), unitgpu.ptr(dq), unitgpu.ptr(dr), unitgpu.ctypes.c_int(n)])
    q, r = unitgpu.host(dq, np.uint32).astype(np.uint64), unitgpu.host(dr, np.uint32).astype(np.uint64)
    bad_dev = int(np.count_nonzero(q != X // P)) + int(np.count_nonzero(r != X % P))
    # (d) Every 32-bit x on the device, for a set of divisors: the divisors the program really uses the functions
    # with (pattern periods, small and threshold primes, the largest medium primes possible) and the extremes.
    periods = [8 * a * b * c for a, b, c in mod.GROUPS]
    divs = sorted(set(periods + [2, 3, 5, 7, 53, 59, 61, 67, 71, 97, 101, 599, 601, 19997, 20011, 686267, 686339,
                                 int(sympy.prime(262144)), int(sympy.prime(262145)), 2**31 - 1, 2**31]
                      + [int(sympy.prime(rng.randrange(16, 262144))) for _ in range(40)]))
    out = torch.zeros(1, dtype=torch.int64, device="cuda")
    for p in divs:
        for part in range(16):
            ug.launch("t_div_all", 64, 1024, [unitgpu.ctypes.c_uint(p), unitgpu.ctypes.c_uint((1 << 32) // p),
                                              unitgpu.ctypes.c_uint(part << 28), unitgpu.ptr(out)])
    bad_all = int(out.item())
    result("C2 reciprocal division", bad + bad_dev + bad_all,
           f"host emulation exhaustive p<=2000, x<65536: {bad} wrong; device on {n} boundary and random cases: {bad_dev} wrong; "
           f"device over all 2^32 x for {len(divs)} divisors: {bad_all} wrong")


# ------------------------------------------------------------------------------------------ C3
def c3():
    bad = checked = 0
    for ngroups in (1, 4, 8):
        for threads in (256, 1024):
            words, meta = mod.presieve_patterns(mod.GROUPS[:ngroups], threads)
            for gi, g in enumerate(mod.GROUPS[:ngroups]):
                first, P, inv, adv = (int(v) for v in meta[4 * gi: 4 * gi + 4])
                q = g[0] * g[1] * g[2]
                bad += P != 8 * q or inv != (1 << 32) // P or adv != (32 * threads) % P
                nbits = P + 64
                bits = np.unpackbits(words[first: first + -(-nbits // 32)].view(np.uint8), bitorder="little")[:nbits].astype(bool)
                i = np.arange(nbits, dtype=np.int64)
                num = 30 * (i // 8) + np.array(R30, dtype=np.int64)[i % 8]
                want = (num % g[0] != 0) & (num % g[1] != 0) & (num % g[2] != 0)
                bad += int(np.count_nonzero(bits != want))
                # the pattern really repeats with period P (so the 64 spare bits equal the first 64)
                bad += int(np.count_nonzero(bits[P:P + 64] != bits[:64]))
                checked += nbits
    result("C3 pre-sieve patterns", bad, f"{checked} pattern bits equal 'not divisible by the group's primes'; period, reciprocal and step per group correct")


# ------------------------------------------------------------------------------------------ C4
def c4(ug):
    # setup() on the device against exact integers. Chunks: random ones up to 10^15, plus for each prime the
    # chunks before, at and after its square. Primes: the smallest medium primes, threshold primes, random
    # medium primes up to the largest the work-item table can hold.
    primes = [53, 59, 61, 67, 71, 73, 599, 601, 19997, 20011, 686267, 686339] + [int(sympy.prime(rng.randrange(16, 262144))) for _ in range(3000)]
    BL, BO, PP, ALL = [], [], [], []

    def add(chunk, p, all_flag):
        j = rng.randrange(0, min(1024, chunk + 1))            # position of the chunk inside its batch
        BL.append((chunk - j) * SPAN); BO.append(j * SPAN); PP.append(p); ALL.append(all_flag)

    for p in primes:
        sq = p * p // SPAN
        for c in {0, max(0, sq - 1), sq, sq + 1, sq + 2}:
            add(c, p, 0)
        for _ in range(20):
            c = rng.randrange(0, 10**15 // SPAN)
            add(c, p, 0)
            if c * SPAN >= p * p:
                add(c, p, 1)                                   # "all" is only ever set for chunks past the square
    n = len(PP)
    P = np.array(PP, dtype=np.uint64)
    inv = np.uint64(1 << 32) // P
    ainv = (P % np.uint64(30)) ** np.uint64(3) % np.uint64(30)
    d_bl, d_bo, d_p = unitgpu.dev(np.array(BL, dtype=np.uint64), np.uint64), unitgpu.dev(BO, np.uint32), unitgpu.dev(P, np.uint32)
    d_inv, d_ainv, d_all = unitgpu.dev(inv, np.uint32), unitgpu.dev(ainv, np.uint32), unitgpu.dev(ALL, np.uint32)
    o_ok, o_d0, o_m = (torch.zeros(n, dtype=torch.int32, device="cuda") for _ in range(3))
    ug.launch("t_setup", -(-n // 256), 256, [unitgpu.ptr(t) for t in (d_bl, d_bo, d_p, d_inv, d_ainv, d_all, o_ok, o_d0, o_m)] + [unitgpu.ctypes.c_int(n)])
    ok, d0, m30 = (unitgpu.host(t, np.uint32) for t in (o_ok, o_d0, o_m))
    bad = started = 0
    for i in range(n):
        p, lo = PP[i], BL[i] + BO[i]
        first = max(p * p, -(-lo // p) * p)                    # smallest multiple of p that is >= lo and >= p*p
        if p * p >= lo + SPAN:                                  # the square lies beyond this chunk: not started
            bad += ok[i] != 0
            continue
        started += 1
        # started: the reported position must be exactly that first multiple (it may lie beyond the chunk)
        bad += not (ok[i] == 1 and lo + int(d0[i]) == first and int(m30[i]) == (first // p) % 30)
    result("C4 starting positions", bad, f"{n} (chunk, prime) cases up to 10^15, {started} started: offset and multiplier residue equal the first multiple >= max(lo, p^2)")


# ------------------------------------------------------------------------------------------ C5
def c5():
    bad = 0
    # Walk items: trip count tw = ((span // p + 1) * 8) // 30 + 2 must be >= the most multipliers coprime to 30
    # among any (span // p + 1) consecutive integers. Reduces to windows of 0..29 integers plus whole periods.
    worst = 0
    for w in range(0, 400):
        most = max(sum(1 for m in range(s, s + w) if math.gcd(m, 30) == 1) for s in range(30))
        worst = max(worst, most - (w * 8) // 30)
        bad += most > (w * 8) // 30 + 2
    # Bucket scatter: trips = (batch_span * 8) // (p0 * 30) + 9 must cover the multipliers coprime to 30 of any
    # prime p >= p0 inside a batch: at most floor(batch_span / p0) + 1 consecutive integers.
    for L in list(range(0, 3000)) + [rng.randrange(3000, 10**7) for _ in range(2000)]:
        w = L + 1
        most = 8 * (w // 30) + max(sum(1 for m in range(s, s + w % 30) if math.gcd(m, 30) == 1) for s in range(30))
        bad += most > (L * 8) // 30 + 9
    # Bucket count: trips2 = (batch_span * 5760) // (p0 * 30030) + 34 against the most multipliers coprime to 30030
    # in a window. Exact maximum over all 30030 window starts, for every window length mod 30030 (prefix sums).
    cop = np.array([math.gcd(r, 30030) == 1 for r in range(30030)], dtype=np.int64)
    pre = np.concatenate([[0], np.cumsum(np.concatenate([cop, cop]))])
    margin = 0
    for w in range(0, 30030):
        most = int(np.max(pre[w:w + 30030] - pre[:30030]))      # windows [s, s + w) for all s
        margin = max(margin, most - (w * 5760) // 30030)
        # worst case inside the kernel: w = floor(L) + 1 integers while the formula uses L = w - 1
        bad += most > ((w - 1) * 5760) // 30030 + 34 if w else 0
    bad += margin > 7                                           # Lemma 3: at most floor(5760 w / 30030) + 7
    # The 30030 wheel of the host: residues, one-byte gaps (largest 22), and position table.
    W = [r for r in range(30030) if math.gcd(r, 30030) == 1]
    g = [(W[(i + 1) % len(W)] - W[i]) % 30030 for i in range(len(W))]
    bad += len(W) != 5760 or max(g) != 22
    # Scatter's resume state: from any multiplier coprime to 30, at most 4 wheel-30 steps reach one that is also
    # coprime to 7, 11 and 13, and the distance fits the 5 bits it is stored in.
    steps_max = dist_max = 0
    for m in range(30030):
        if math.gcd(m, 30) != 1:
            continue
        k, mm = 0, m
        while math.gcd(mm, 1001) != 1:
            mm += next(d for d in range(1, 8) if math.gcd(mm + d, 30) == 1)
            k += 1
        steps_max, dist_max = max(steps_max, k), max(dist_max, mm - m)
    bad += steps_max > 4 or dist_max > 18                       # Lemma 3 (the field has room for 31)
    result("C5 loop bounds", bad, f"walk bound holds (worst excess over 8w/30: {worst}); scatter +9 holds; count +34 holds (worst excess {margin}); "
                                 f"30030 wheel: 5760 residues, largest gap {max(g)}; resume needs at most {steps_max} steps, distance at most {dist_max}")


# ------------------------------------------------------------------------------------------ C6
def c6():
    bad = cases = 0
    base = mod.primes_upto(4 * 10**6)
    # The program's own base-prime generator against an independent sieve, and its count up to sqrt(10^15).
    import oracle
    bad += not np.array_equal(base, np.nonzero(oracle.is_prime_block(0, 4 * 10**6 + 1))[0])
    top = math.isqrt(mod.MAX_N)
    every = mod.primes_upto(top)
    bad += len(every) != vlib.primecount_below(top + 1)
    # Primes that share a work item are 4 or 32 consecutive primes >= 17. Lemma 7 uses that the largest is
    # less than 10 times (2 times for 4 primes) the smallest, for every prime that can be a medium prime.
    cand = every[every >= 17].astype(np.float64)
    ratio32, ratio4 = float(np.max(cand[31:] / cand[:-31])), float(np.max(cand[3:] / cand[:-3]))
    bad += ratio32 >= 10 or ratio4 >= 2
    ALL = 10**9
    for sw, th in ((24512, 1024), (6128, 512), (3072, 256)):
        seg_bits, span, warps = sw * 32, sw * 32 // 8 * 30, th // 32
        for large in (seg_bits * 7 // 8, 700, 5000, 2_000_000):
            for t1, t2, walk in ((0, 600, 20000), (ALL, 600, 20000), (0, ALL, 20000), (0, 0, ALL), (0, 0, 0), (300, 3000, 30000)):
                med = base[(base > 47) & (base < large)]
                layout, table, n_items = mod.build_items(med, seg_bits, span, warps, t1, t2, walk)
                cases += 1
                real = layout[layout != mod.NO_PRIME]
                bad += not np.array_equal(real, med.astype(np.uint32))              # every medium prime exactly once, in order
                seen = np.zeros(len(layout), dtype=np.int32)
                tab = table.reshape(max(1, n_items), warps)
                for w in range(warps):
                    ended = False
                    for desc in tab[:, w].tolist():
                        typ, idx, tw = desc >> 28, desc & 0x3FFFF, (desc >> 18) & 0x3FF
                        if typ == mod.ITEM_END:
                            ended = True
                            bad += desc != 0
                            continue
                        bad += ended                                               # no item after the end marker
                        size = {mod.ITEM_SHARED: 1, mod.ITEM_QUAD: 4, mod.ITEM_RUNS: 32, mod.ITEM_WALK: 32}[typ]
                        seen[idx: idx + size] += 1
                        p0 = int(layout[idx])
                        want = mod.ITEM_SHARED if p0 < t1 else mod.ITEM_QUAD if p0 < t2 else mod.ITEM_RUNS if p0 < walk else mod.ITEM_WALK
                        part = layout[idx: idx + size].astype(np.int64)
                        bad += typ != want or p0 == mod.NO_PRIME or p0 != int(part.min())   # lane 0 holds the item's smallest prime
                        bad += bool(np.any(np.diff(part) < 0))                              # unused slots (0xFFFFFFFF) only at the end
                        if typ == mod.ITEM_WALK:
                            need = ((span // p0 + 1) * 8) // 30 + 2
                            bad += tw != (need if need < 1024 else 0)
                bad += not np.all(seen == 1)                                        # every slot belongs to exactly one item
    result("C6 work-item dispatch", bad, f"{cases} settings: every medium prime in exactly one item, item type follows the thresholds, "
                                         f"lane 0 is the smallest prime, padding only at the end, walk trip counts as specified; "
                                         f"largest/smallest of 32 consecutive primes at most {ratio32:.3f}, of 4 at most {ratio4:.3f}")


# ------------------------------------------------------------------------------------------ C7
def c7():
    """Run the unmodified count_primes() and, after bucket_scatter of chosen batches, copy the bucket buffers
    back and compare them with an exact enumeration of the hits."""
    W = np.array([r for r in range(30030) if math.gcd(r, 30030) == 1], dtype=np.int64)
    widx = {int(r): i for i, r in enumerate(W)}
    res30 = np.array(R30, dtype=np.int64)
    totals = dict(batches=0, hits=0, bad=0)

    def run(n, sw, th, pick, **kw):
        gpu = mod.Gpu(sw, th)
        span = sw * 32 // 8 * 30
        state = {"batch_index": -1, "pre": None}

        def on(when, name, blocks, threads, params):
            a = params[1]
            if name == "bucket_count" and when == "before":
                state["batch_index"] += 1
                if pick(state["batch_index"]):
                    state["pre"] = unitgpu.read_dev(gpu, a[2].value, a[1].value, np.uint64)
            if name == "bucket_scatter" and when == "after" and pick(state["batch_index"]):
                primes = unitgpu.read_dev(gpu, a[0].value, a[1].value, np.uint32).astype(np.int64)
                count, batch_lo, batch_span, batch = a[1].value, a[3].value, a[4].value, a[5].value
                post = unitgpu.read_dev(gpu, a[2].value, count, np.uint64)
                seg_start = unitgpu.read_dev(gpu, a[6].value, batch + 1, np.uint32).astype(np.int64)
                TB, nb = threads, blocks
                offs = unitgpu.read_dev(gpu, a[7].value, nb * batch, np.uint32).astype(np.int64).reshape(nb, batch)
                nhits = int(seg_start[batch])
                bucket = unitgpu.read_dev(gpu, a[8].value, nhits, np.uint32).astype(np.int64) if nhits else np.zeros(0, dtype=np.int64)
                pre = state["pre"]
                bad = 0
                exp_cnt = np.zeros((nb, batch), dtype=np.int64)
                exp_keys = []
                hi = batch_lo + batch_span
                for k in range(count):
                    p = int(primes[k])
                    # exact list of multipliers m >= p, coprime to 30030, with batch_lo <= p*m < hi
                    m_lo = max(p, -(-batch_lo // p))
                    m_hi = (hi - 1) // p
                    if m_hi >= m_lo:
                        ms = np.arange(m_lo, m_hi + 1, dtype=np.int64)
                        ms = ms[np.gcd(ms, 30030) == 1]
                        off = ms * p - batch_lo
                        s = off // span
                        x = off - s * span
                        bit = 8 * (x // 30) + np.searchsorted(res30, x % 30)
                        np.add.at(exp_cnt[k // TB], s, 1)
                        exp_keys.append(s * (1 << 20) + bit)       # (chunk, wheel bit) as one sortable key
                    # next state: smallest multiplier coprime to 30 with p*m >= hi, never below p
                    m_next = max(p, -(-hi // p))
                    while math.gcd(m_next, 30) != 1:
                        m_next += 1
                    dm = 0
                    while math.gcd(m_next + dm, 1001) != 1 or math.gcd(m_next + dm, 30) != 1:
                        dm += 1
                    started = (int(pre[k]) & ((1 << 43) - 1)) * p < hi       # a prime whose square lies beyond the batch keeps its state
                    want = (m_next | (dm << 43) | (widx[(m_next + dm) % 30030] << 48)) if started else int(pre[k])
                    bad += int(post[k]) != want
                # counts -> prefix sums -> offsets
                tot = exp_cnt.sum(axis=0)
                exp_start = np.concatenate([[0], np.cumsum(tot)])
                bad += not np.array_equal(seg_start, exp_start)
                bad += not np.array_equal(offs, np.cumsum(exp_cnt, axis=0) - exp_cnt)
                # bucket contents: the entries stored in chunk s's range must be exactly the expected hits of chunk s
                # (as a multiset: the order inside a bucket depends on thread timing and does not matter)
                want_keys = np.sort(np.concatenate(exp_keys)) if exp_keys else np.zeros(0, dtype=np.int64)
                if len(bucket) == int(exp_start[-1]):
                    got_keys = np.sort(np.repeat(np.arange(batch, dtype=np.int64), tot) * (1 << 20) + bucket)
                    bad += not np.array_equal(got_keys, want_keys)
                else:
                    bad += 1
                totals["batches"] += 1
                totals["hits"] += int(exp_start[-1])
                totals["bad"] += bad

        exp = vlib.primecount_below(n)
        got = mod.count_primes(unitgpu.SpyGpu(gpu, on), n, **kw)
        log.check(n, exp, got, "primecount", f"seg_words={sw},threads={th},{kw}", note="count with the spy attached")

    run(3 * 10**8, 3072, 256, lambda b: True, large=700, walk=0, batch=64)          # 13 batches, primes 701..17,320 in buckets
    run(2 * 10**9, 6128, 512, lambda b: b in (0, 1, 2, 7, 20, 21), large=5000, batch=128, groups=3)
    run(10**12, 24512, 1024, lambda b: b in (0, 157, 158, 331), )                    # default settings: real bucket primes
    result("C7 buckets", totals["bad"], f"{totals['batches']} batches, {totals['hits']} hits: counts per block and chunk, prefix sums, "
                                        f"offsets, bucket contents and the saved next state all equal the exact enumeration")


which = sys.argv[1:] or ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
ug = unitgpu.UnitGpu(mod) if {"C2", "C4"} & set(which) else None
for name in which:
    {"C1": c1, "C2": lambda: c2(ug), "C3": c3, "C4": lambda: c4(ug), "C5": c5, "C6": c6, "C7": c7}[name]()
sys.exit(1 if log.done(f"Sections {which}.") else 0)
