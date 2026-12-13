"""Fill the line numbers of the frozen gpu_sieve5.py into the proof document.

Usage: python make_source_map.py
Reads docs/CORRECTNESS_PROOF.template.md, replaces every {S:label} by "lines a-b" of the program
under test (found through the anchors below, each of which must occur exactly once), replaces
{REVISION} and {SHA256}, and writes docs/CORRECTNESS_PROOF.md. A table of all labels is put where
the template says {SOURCE_MAP}. If the program changes, rerun this: a missing or ambiguous anchor
stops the script. That is all it checks: it does not know whether the text still fits the code.
"""
import hashlib
import os
import re

import vlib

# label: (first-line anchor, last-line anchor or number of lines, what it is)
MAP = {
    "wheel": ("#define WHEEL 0x1D1713110D0B0701ULL", "225, 224};", "wheel constants, wres, wgap, WALK_TAB"),
    "divinv": ("__device__ __forceinline__ u32 div_inv(", 8, "div_inv and mod_inv"),
    "nxt_layout": ("// nxt[k] packs three things", 8, "description of the per-prime bucket state"),
    "bucket_count": ('extern "C" __global__ void bucket_count(', "// ---- Step 2: running totals", "bucket_count kernel"),
    "bucket_scan": ('extern "C" __global__ void bucket_scan(', "// ---- Step 3: repeat the walk", "bucket_scan kernel"),
    "bucket_scatter": ('extern "C" __global__ void bucket_scatter(', "remember where to resume", "bucket_scatter kernel"),
    "setup": ("__device__ __forceinline__ bool setup(", "// ---- Once per batch:", "setup(): where a medium prime starts in a chunk"),
    "prep": ('extern "C" __global__ void prep(', 8, "prep kernel"),
    "sieve_head": ('extern "C" __global__ void sieve(', "const u32 threads = blockDim.x;", "sieve kernel: which chunk a block is"),
    "sieve_a": ("// ---- Pre-sieve: stamp the repeating patterns", "// ---- Large primes: clear every bit listed", "stamp_patterns(): sieve phase a, pattern stamp"),
    "sieve_b": ("// ---- Large primes: clear every bit listed", "// ---- Count this thread's share", "apply_bucket(): sieve phase b, apply the bucket"),
    "sieve_phases": ("    // ---- a) Pre-sieve patterns ----", "    // ---- c) Medium primes ----", "sieve kernel: phases a and b and the barrier after each"),
    "sieve_c": ("// ---- c) Medium primes ----", "// all crossing-out is finished before counting", "sieve kernel, phase c: medium primes"),
    "item_loop": ("const u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, warps = threads >> 5;", "u32 inv0 = __shfl_sync(0xFFFFFFFFu, inv, 0);", "sieve kernel: a warp works through its column of items"),
    "item_shared": ("// Type 1: the whole warp on one small prime.", "// Type 4: 32 big primes per warp", "mark_shared(): item type 1 (one prime per warp)"),
    "run_helpers": ("// First wheel bit of run r (r = 0..7) of prime p.", "// Type 1: the whole warp on one small prime.", "run_start(), run_rounds(), mark_run(): one run of a prime"),
    "item_quad": ("} else if (type == ITEM_QUAD) {", "} else if (type == ITEM_RUNS) {", "item type 2 (four primes per warp)"),
    "item_runs": ("} else if (type == ITEM_RUNS) {", "// Type 4 (ITEM_WALK).", "item type 3 (32 primes per warp, by runs)"),
    "item_walk": ("// Type 4: 32 big primes per warp", "// rotate to the next gap", "mark_walk(): item type 4 (32 primes per warp, walking)"),
    "item_walk_call": ("// Type 4 (ITEM_WALK).", "mark_walk(bits, p, d0, m30, ok, trips);", "item type 4: trip count and call"),
    "count_survivors": ("// ---- Count this thread's share of the bits still set", "    return local;", "count_survivors(): a thread's share of the count"),
    "sieve_d": ("// ---- d) Count ----", "if (threadIdx.x == 0) atomicAdd(out, (unsigned long long)block_count);", "sieve kernel, phase d: count"),
    "gpu_checks": ("seg_words, threads = operator.index(seg_words), operator.index(threads)", 8, "Gpu: chunk and thread checks"),
    "shmem_check": ("code = self.cuda.cuFuncSetAttribute(", 5, "Gpu: shared-memory request and refusal"),
    "primes_upto": ("def primes_upto(limit):", "    return np.nonzero(s)[0]", "primes_upto"),
    "patterns": ("def presieve_patterns(groups, threads):", "    return np.concatenate(parts), np.array(meta, dtype=np.uint32)", "presieve_patterns"),
    "build_items": ("def build_items(med, seg_bits, span, warps, t1, t2, walk):", "    return np.array(layout or [NO_PRIME], dtype=np.uint32), table.reshape(-1), n_items", "build_items"),
    "n_checks": ("    n = operator.index(n)", "        return 0", "count_primes: argument checks and N <= 2"),
    "classes": ("    # --- Split the sieving primes (all primes up to sqrt(n)) into classes ---", "    big = base[base >= large]", "count_primes: prime classes"),
    "records": ("def _medium_tables(med, seg_bits, span, threads, t1, t2, walk):", "        all_from=int(med[-1]) ** 2 if len(med) else 0)", "_medium_tables: per-prime records and the medium-prime guard"),
    "g_end": ("def _plan_batches(n, seg_bits, span, big, batch):", "    return g_end, n_segs, batch", "_plan_batches: number of wheel bits below N, chunks, batch size"),
    "bucket_guards": ("    # The bucket kernels keep offsets inside a batch in 32 bits", "            \"--large is too small for this N", "_bucket_tables: bucket guards"),
    "nxt_init": ("    # Each large prime starts at multiplier m = p", "    seg_start = dev_empty(batch + 1)", "_bucket_tables: initial bucket state and buffer sizes"),
    "batch_guard": ("    # setup() adds (batch start mod p) to a chunk's offset in the batch, in 32 bits.", 3, "count_primes: batch guard for medium primes"),
    "launch_args": ("    pat_words, meta_arr = presieve_patterns(use_groups, threads)", "                          ptr(out)])", "count_primes: tables, the zeroed total and the kernel arguments"),
    "main_loop": ("    for start in range(0, n_segs, batch):", "    total = int(out.item())", "count_primes: the loop over batches"),
    "final_sum": ("    # The wheel never stores 2, 3, 5, and the patterns cross out their own primes", 2, "count_primes: final sum"),
    "parse_limit": ("def parse_limit(text):", "    return int(d)", "parse_limit"),
}


# Labels that stand for whole C functions: the range runs to the function's closing brace (the
# first "}" in column 0), whatever the end anchor in MAP is.
TO_BRACE = {"bucket_count", "bucket_scan", "bucket_scatter", "setup", "sieve_a", "sieve_b", "item_shared", "item_walk",
            "count_survivors"}
# Labels whose end anchor is the first line of the NEXT piece of code: the range stops before it.
BEFORE = {"run_helpers", "item_quad", "item_runs", "sieve_phases"}


def main():
    text = open(vlib.SIEVE, encoding="utf-8").read()
    lines = text.split("\n")

    def find(anchor, after=0):
        hits = [i for i, ln in enumerate(lines) if anchor in ln and i >= after]
        if after == 0:
            assert len(hits) == 1, f"anchor must occur exactly once, found {len(hits)}: {anchor!r}"
        assert hits, f"end anchor not found: {anchor!r}"
        return hits[0]

    ranges = {}
    for label, (start, end, what) in MAP.items():
        a = find(start)
        if label in TO_BRACE:
            assert isinstance(end, str) and find(end, a + 1) > a
            b = next(i for i in range(a, len(lines)) if lines[i] == "}")
        elif label in BEFORE:
            b = find(end, a + 1) - 1
            while not lines[b].strip():
                b -= 1
        else:
            b = a + end - 1 if isinstance(end, int) else find(end, a + 1)
        ranges[label] = (a + 1, b + 1, what)

    docs = os.path.join(vlib.VERIFY, "docs")
    tpl = open(os.path.join(docs, "CORRECTNESS_PROOF.template.md"), encoding="utf-8").read()
    used = set(re.findall(r"\{S:([a-z_0-9]+)\}", tpl))
    assert used <= set(ranges), f"unknown labels in the template: {used - set(ranges)}"
    table = ["| Label | Lines | What |", "|---|---|---|"] + [f"| {k} | {a}-{b} | {w} |" for k, (a, b, w) in ranges.items()]
    out = re.sub(r"\{S:([a-z_0-9]+)\}", lambda m: "lines {}-{}".format(*ranges[m.group(1)][:2]), tpl)
    out = out.replace("{SOURCE_MAP}", "\n".join(table)).replace("{REVISION}", vlib.revision())
    out = out.replace("{SHA256}", hashlib.sha256(open(vlib.SIEVE, "rb").read()).hexdigest())
    open(os.path.join(docs, "CORRECTNESS_PROOF.md"), "w", encoding="utf-8", newline="\n").write(out)
    print(f"wrote CORRECTNESS_PROOF.md for revision {vlib.revision()}: {len(ranges)} labels, {len(used)} used in the text")


main()
