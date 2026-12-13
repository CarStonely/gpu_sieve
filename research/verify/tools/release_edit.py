"""Release clean-up of gpu_sieve5.py after the audit. Usage: python release_edit.py <in.py> <out.py>

What it changes, and nothing else:
  H1  the guards on integer sizes become explicit errors (SettingsError, a ValueError; an assert disappears under
      "python -O"), and two of them are tightened to what the kernels really need:
        - multiplier field: (n + batch_span) // smallest bucket prime + 64 < 2^43
        - medium primes:    4 * (max(SPAN, p) + 29 * p) < 2^32
  H2  illegal chunk / thread shapes are refused with a clear SettingsError.
  H3  comments that described older versions of the code are corrected.
The GPU kernels' code is untouched: only comments inside the kernel text change, and
cubin_cmp.py must report identical machine code before and after.
Every replacement must match exactly once, otherwise the script stops without writing.
"""
import sys

src = open(sys.argv[1], encoding="utf-8").read()


def swap(old, new):
    global src
    assert src.count(old) == 1, f"expected exactly one match, found {src.count(old)}: {old[:70]!r}"
    src = src.replace(old, new)


def line_with(sub):
    hits = [ln for ln in src.split("\n") if sub in ln]
    assert len(hits) == 1, f"expected one line with {sub!r}, found {len(hits)}"
    return hits[0]


# ---------------------------------------------------------------- H3: comments
swap("""# Size of one chunk in 32-bit words. 24512 words is just under 96 KB, the most
# shared memory one block can have on this GPU generation. Must be a multiple
# of 8 words so that SPAN stays a multiple of 30.
""", """# Size of one chunk in 32-bit words. 24512 words is just under 96 KB, close to
# the most shared memory one block can have on this GPU generation. (SPAN, the
# numbers one chunk covers, is 120 * SEG_WORDS: always a multiple of 30.)
""")
swap("    // batch_span * 8/30 / p stored multiples in the batch; +9 is safety margin.\n",
     "    // batch_span * 8/30 / p + 8 stored multiples in the batch (8 per full turn of\n"
     "    // the wheel, at most 8 more in a partial turn); the +9 also covers rounding down.\n")
old = line_with("which wheel residue m is (0..7)")
swap(old + "\n", "    u32 wi = (u32)(st >> 48);   // position of that multiplier in the 30030 wheel\n")
old = line_with("m mod 7, 11 and 13 with small counters instead of dividing every step.")
swap("    // by the first pre-sieve pattern, so it is not worth a bucket entry. Track\n" + old + "\n    \n",
     "    // by the first pre-sieve pattern, so it is not worth a bucket entry: the\n"
     "    // walk visits only multipliers coprime to 30030, stepping through sg.\n")
old = line_with("// g <= 6, so one subtraction is enough")
swap(old + "\n            \n            \n", "")
swap("// One thread per prime slot. Unused slots (0xFFFFFFFF) just get a value nobody reads.\n",
     "// One thread per prime slot. Unused slots (0xFFFFFFFF) just get a value nobody reads.\n"
     "// rb is the sieve kernel's record array mi: the value goes into the third word of\n"
     "// each prime's 16-byte record.\n")
swap("""//   mp, mi, rb      medium primes laid out item by item, their reciprocals
//                   and their prep values. A word of mi holds floor(2^32 / p)
//                   in its low 29 bits and, in its top 3 bits, which wheel
//                   residue 1/p mod 30 is.
""", """//   mp, mi          medium primes laid out item by item. mi holds one 16-byte
//                   record per prime slot: p, floor(2^32 / p), the prep value
//                   (written by the prep kernel for every batch) and 1/p mod 30.
//   rb              not read any more (kept so the argument list stays the same)
""")
swap("""    // and warps never wait for each other. An item is (type << 28) | index of
    // its first prime in mp[].
""", """    // and warps never wait for each other. An item is (type << 28) | (trip
    // count of a walk item << 18) | index of its first prime slot.
""")
swap("""            // wi = index of the first wheel residue >= m30, found by counting
            // the residues below m30.
""", """            // WALK_TAB[m30] gives the distance from m30 up to the first wheel residue
            // (low 3 bits) and where the list of gaps must start for that residue.
""")
swap("""    # Per prime, for the kernel's div_inv / mod_inv and for setup(): floor(2^32 / p) in the low
    # 29 bits; in the top 3 bits, which wheel residue 1/p mod 30 is (1/p = p^3 mod 30, as p^4 = 1).
    # (An unused slot gets reciprocal 1 and residue 0; nobody uses them.)
    lay = layout.astype(np.uint64)
    assert len(med) == 0 or (int(med[0]) > 8 and 29 * int(med[-1]) < 2**32)
    which = np.zeros(30, dtype=np.uint64)
    which[list(WHEEL)] = np.arange(8, dtype=np.uint64)
""", """    # One 16-byte record per prime slot, for the kernel's div_inv / mod_inv and for setup():
    # p, floor(2^32 / p), a word that prep fills in for every batch, and 1/p mod 30
    # (1/p = p^3 mod 30, as p^4 = 1). An unused slot holds values nobody uses.
    lay = layout.astype(np.uint64)
    # The sieve kernel computes 4 * (d0 + p * delta) in 32 bits, where d0 < max(SPAN, p) and delta <= 29.
    if len(med) and 4 * (max(SPAN, int(med[-1])) + 29 * int(med[-1])) >= 2**32:
        raise SettingsError("medium primes too large for 32-bit offsets; use a smaller --large")
""")
swap("rb = torch.empty(len(layout), dtype=torch.int32, device=\"cuda\")   # filled by prep, per batch\n",
     "rb = torch.empty(len(layout), dtype=torch.int32, device=\"cuda\")   # not read any more; keeps the argument list\n")
swap("""        table: flattened [n_items x warps] array; entry = (type << 28) | index
            of the item's first prime in layout; 0 (ITEM_END) = no more items.
""", """        table: flattened [n_items x warps] array; entry = (type << 28) |
            (trip count of a walk item << 18) | index of the item's first
            prime in layout; 0 (ITEM_END) = no more items.
""")

# ------------------------------------------------- H1: integer guards
swap("""    assert at <= 2**18, "too many medium primes for the work-item table"
""", """    if at > 2**18:
        raise SettingsError("too many medium primes for the work-item table; use a smaller --large")
""")
swap("""        # The bucket kernels keep offsets inside a batch in 32 bits, and one
        # step moves a prime's offset by at most 6*p.
        assert batch_span + 22 * int(big[-1]) < 2**32, "batch too large"
        assert n // int(big[0]) < 2**43
""", """        # The bucket kernels keep offsets inside a batch in 32 bits, and one
        # step moves a prime's offset by at most 22*p (22 is the largest gap
        # between multipliers coprime to 30030).
        if batch_span + 22 * int(big[-1]) >= 2**32:
            raise SettingsError("batch too large for 32-bit offsets; use a smaller --batch")
        # nxt keeps a multiplier in 43 bits. The largest one stored is the first
        # one past the end of the last batch, plus the distance dm (at most 18).
        if (n + batch_span) // int(big[0]) + 64 >= 2**43:
            raise SettingsError("--large is too small for this N: a multiplier would not fit in 43 bits")
""")
swap("""    assert batch_span + (int(med[-1]) if len(med) else 0) < 2**32, "batch too large"
""", """    if batch_span + (int(med[-1]) if len(med) else 0) >= 2**32:
        raise SettingsError("batch too large for 32-bit offsets; use a smaller --batch")
""")
swap("""    if n <= 2:
        return 0
    SEG_BITS, SPAN, T = gpu.seg_bits, gpu.span, gpu.threads
""", """    bucket_threads = operator.index(bucket_threads)
    if bucket_threads % 32 or not 32 <= bucket_threads <= 1024:
        raise SettingsError(f"bucket_threads must be a multiple of 32 from 32 to 1024, got {bucket_threads}")
    if n <= 2:
        return 0
    SEG_BITS, SPAN, T = gpu.seg_bits, gpu.span, gpu.threads
""")
swap("""        ValueError: n is negative or above MAX_N.
""", """        ValueError: n is negative or above MAX_N.
        SettingsError (a ValueError): the settings ask for
            something the 32-bit offsets or the tables cannot hold (the message
            says which setting to change).
""")

# ------------------------------------------------- H2: chunk / thread shapes
swap("""            seg_words: 32-bit words per chunk.
            threads: threads per chunk (a multiple of 32).
            kernel: alternative kernel source, used by experiments; None means KERNEL.
        \"\"\"
        assert threads % 32 == 0 and (seg_words * 32) % 8 == 0
""", """            seg_words: 32-bit words per chunk (at least 1; the chunk must fit in
                the shared memory of one block).
            threads: threads per chunk (a multiple of 32, from 32 to 1024).
            kernel: alternative kernel source, used by experiments; None means KERNEL.

        Raises:
            SettingsError (a ValueError): the chunk size or thread count is not usable.
        \"\"\"
        seg_words, threads = operator.index(seg_words), operator.index(threads)
        if threads % 32 or not 32 <= threads <= 1024:
            raise SettingsError(f"threads must be a multiple of 32 from 32 to 1024, got {threads}")
        if seg_words < 1:
            raise SettingsError(f"seg_words must be at least 1, got {seg_words}")
""")
swap("""        check(self.cuda.cuFuncSetAttribute(self.sieve, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                           self.shmem), "cuFuncSetAttribute")
""", """        code = self.cuda.cuFuncSetAttribute(self.sieve, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.shmem)
        if code != 0:
            raise SettingsError(f"a chunk of {seg_words} words needs {self.shmem} bytes of shared memory, which this GPU "
                             f"does not give one block (cuFuncSetAttribute error {code})")
""")

# ------------------------------------------------- a named error, reported cleanly by the command line
swap("""class Gpu:
    \"\"\"The compiled kernels for one chunk size, plus what is needed to launch them.
""", """class SettingsError(ValueError):
    \"\"\"A chunk size, thread count or setting that this program cannot run.\"\"\"


class Gpu:
    \"\"\"The compiled kernels for one chunk size, plus what is needed to launch them.
""")
swap("""if __name__ == "__main__":
    main()
""", """if __name__ == "__main__":
    try:
        main()
    except SettingsError as e:
        raise SystemExit(f"gpu_sieve5.py: error: {e}") from None
""")

open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(src)
print("wrote", sys.argv[2])
