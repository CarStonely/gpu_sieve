"""Negative controls: do the tests notice a broken program? Each control breaks one thing ON PURPOSE in a
copy of the kernel source (the program file is not touched) and passes only if the bitmap oracle, the
count comparison or the division test reports the damage. A control that passed silently would mean
the corresponding test proves nothing."""
import sys
import numpy as np
import torch
import oracle
import unitgpu
import vlib

mod = vlib.load_sieve()
log = vlib.Log("NC_negative_controls")
SPAN = mod.SEG_WORDS * 32 // 8 * 30

MUTANTS = [
    ("walk path: wrong wheel gaps", 3 * 10**9, {},
     "#define GAPS  0x26424246u", "#define GAPS  0x26424264u", 1),
    ("four-per-warp and runs paths: too few loop rounds", 3 * 10**8, {},
     "+ 4u) >> 2;", "+ 0u) >> 2;", 1),
    ("set-up: first multiple off by one", 3 * 10**8, {},
     "d0 = p - 1u - mod_inv(rbk + boff, p, inv);", "d0 = p - mod_inv(rbk + boff, p, inv);", 1),
    ("bucket path: last entry of every bucket not applied", 3 * 10**8, dict(large=700, walk=0),
     "seg_start[blockIdx.x + 1], threads);", "seg_start[blockIdx.x + 1] - (seg_start[blockIdx.x + 1] > seg_start[blockIdx.x] ? 1u : 0u), threads);", 1),
    ("pre-sieve: pattern phase off by one bit", 3 * 10**8, {},
     "u32 x = mod_inv(first_x[g] + 32u * threadIdx.x, period, meta[4 * g + 2]);", "u32 x = mod_inv(first_x[g] + 32u * threadIdx.x + 1u, period, meta[4 * g + 2]);", 1),
    ("counting: the number 1 counted as prime", 10**6, {},
     "if (w == 0 && first_chunk) v &= ~1u;", "if (w == 0 && first_chunk) v &= ~0u;", 1),
    ("counting: bits at or above N not masked", 10**6 + 3, {},
     "if (r < 32) v &= (1u << r) - 1;", "if (r < 32) v &= ~0u;", 1),
]
for name, n, kw, old, new, occurrences in MUTANTS:
    assert mod.KERNEL.count(old) == occurrences, (name, mod.KERNEL.count(old))
    o = oracle.Oracle(mod, kernel_src=mod.KERNEL.replace(old, new))
    nc = max(1, -(-n // SPAN))
    total, maps = o.run(n, range(nc), **kw)
    fp = fn = 0
    ref = oracle.is_prime_block(0, nc * SPAN)
    pre = [p for g in mod.GROUPS[:mod.DEFAULT_GROUPS] for p in g]
    for c in range(nc):
        got = oracle.decode(maps[c])
        nums = oracle.numbers_of_bits(c, SPAN, o.seg_bits)
        normal = (nums < n) & (nums != 1) & ~np.isin(nums, pre)
        want = ref[nums]
        fp += int(np.count_nonzero(got & ~want & normal))
        fn += int(np.count_nonzero(~got & want & normal))
    count_wrong = total != vlib.primecount_below(n)
    detected = fp + fn > 0 or count_wrong
    log.check(n, "detected", "detected" if detected else "NOT DETECTED", "bitmap oracle / primecount", str(kw) or "default",
              note=f"{name}: {fp} false positives, {fn} false negatives, count {'wrong' if count_wrong else 'unchanged'}")
    print(f"{name}: {fp} false positives, {fn} false negatives, count {'wrong' if count_wrong else 'unchanged'} -> {'detected' if detected else 'NOT DETECTED'}", flush=True)
    del o
    torch.cuda.empty_cache()

# Division test: a reciprocal that is 2 too small must be reported by the all-x device test.
ug = unitgpu.UnitGpu(mod)
out = torch.zeros(1, dtype=torch.int64, device="cuda")
# (All sixteen parts, as in the real test. For x below 2^28 a reciprocal that is 2 too small still gives a
# quotient at most one too low, which the routine's own correction step repairs: the first version of this
# control used only that part and, correctly, saw nothing.)
for part in range(16):
    ug.launch("t_div_all", 64, 1024, [unitgpu.ctypes.c_uint(601), unitgpu.ctypes.c_uint((1 << 32) // 601 - 2),
                                      unitgpu.ctypes.c_uint(part << 28), unitgpu.ptr(out)])
log.check("div", "detected", "detected" if out.item() > 0 else "NOT DETECTED", "device divide", note=f"wrong reciprocal: {out.item()} mismatches reported")
print(f"division with a wrong reciprocal: {out.item()} mismatches reported", flush=True)
sys.exit(1 if log.done() else 0)
