# Correctness argument for gpu_sieve5.py

Frozen revision `f9a26ec131d33507` (SHA-256 `f9a26ec131d33507e5575f5e9782255a82360fb7fab58c4205f3250dd60f1ec4`). All line numbers below are for exactly that file;
they are filled in by `tools/make_source_map.py`, which stops if one of its anchor lines is missing
or ambiguous. That is all the tool checks; whether the text still fits the code is a matter of
reading (section 0).

## 0. Status of this document

This is a written mathematical argument, mapped to source lines, that the program returns the
number of primes below N. It was written by the author of the program and has not been checked by a proof assistant. It
is therefore an informal argument and does not amount to a formal proof, and the program should
be described as tested and argued correct. Section 9 lists what the argument assumes without
proof.

It has been checked a second time, in three separate passes: one each for the wheel, pattern
and counting sections, the medium-prime section and the large-prime section. Each pass compared
the text with the code line by line and built its own CPU model of its part of the kernel to
compare with brute force. They found one real defect in the program (a setting that was not
checked to be an integer), one untrue sentence about concurrency, and a number of missing steps,
missing assumptions and wrong line references. `results/proof_review.md` lists every finding and
what was done about it; this version has them worked in. Nobody other than the author has
reviewed it.

Three kinds of support are used, and each statement is marked with the kind it rests on.

- [A] marks support by argument, that is, reasoning written out in this document.
- [M] marks support by exhaustive machine check. The statement is finite and a named test checks
  it completely (for example, a property of all 30,030 positions of a wheel).
- [T] marks support by test only. This is evidence and does not constitute proof (for example,
  that the compiled kernels behave as the source says).

## 1. The statement

**Claim.** Let N be an integer with 0 <= N <= 10^15, and let the chunk size, thread count and
settings be ones the program accepts. Then `count_primes(gpu, N)` returns the number of primes p
with p < N.

A value is accepted under the following conditions. N and every setting must be integers, and
anything else is refused with a TypeError before it is used (lines 1238-1250, lines 858-865; test T09). The settings `batch` and
`groups` are clamped to their allowed range and are never refused (lines 1134-1146, lines 1257-1263). Every
other value that the 32-bit fields or the tables cannot hold is refused with a SettingsError
(section 8).

N itself is not counted. The command line passes the exact integer written by the user
(lines 1324-1343; test T09) and refuses anything that is not a whole number in range.

## 2. Notation and layout

- W = {1, 7, 11, 13, 17, 19, 23, 29}: the remainders mod 30 that are coprime to 30 ("wheel").
- Only numbers coprime to 30 get a bit. The number 30a + W[k] has *global bit index* 8a + k.
- A chunk has SEG_BITS = 32 * SEG_WORDS bits and covers SPAN = 30 * SEG_BITS / 8 = 120 * SEG_WORDS
  consecutive numbers. Chunk s covers [s * SPAN, (s + 1) * SPAN); its first number `lo` is a
  multiple of 30 and its first global bit is Gb = s * SEG_BITS (lines 732-746). In the kernel
  source Gb is called `first_bit`, and T, the number of threads per chunk, is called `threads`.
- A batch is up to 1,024 consecutive chunks handled by one round of kernel launches.
- *Pattern primes*: the first 3g primes from 7 on, g = number of pattern groups, 1 <= g <= 8.
  All of them are used, also those above isqrt(N).
- Sieving primes: all primes q with 7 <= q <= isqrt(N) (lines 1257-1263). Those that are not pattern
  primes are split into *medium primes* (below the cut-off `large`) and *large primes* (the
  rest).

## 3. Lemmas about the wheel

**Lemma 1 (bit formula) [A, M].** Let lo be a multiple of 30 and B >= 1. The map
x -> floor(4x / 15) is an increasing bijection from {x in [0, 30B) : gcd(lo + x, 30) = 1} onto
[0, 8B). So the offset x of a number in its chunk determines its bit, and that bit is the chunk's
bit number (global index) - Gb.

*Proof.* Write x = 30a + r with r in W. Then 4x/15 = 8a + 4r/15, and floor(4r/15) for
r = 1, 7, 11, 13, 17, 19, 23, 29 is 0, 1, 2, 3, 4, 5, 6, 7. Checked by machine for 4,096 blocks
in component test C1, which also compares the wheel constants of the kernel (lines 253-270) with
independently computed tables. Consequence: moving a number by 30p moves its bit by exactly 8p.

**Lemma 2 (what has to be cleared) [A].** Let n be coprime to 30 with 1 < n < N. Then n is
composite if and only if n = q * m for a sieving prime q and an integer m >= q that is coprime to
30.

*Proof.* If n = q * m with m >= q >= 7 then n is composite. Conversely let q be the smallest
prime factor of a composite n. Then q >= 7 because n is coprime to 30, and q^2 <= n <= N - 1, so
q <= isqrt(N): q is a sieving prime. m = n / q >= q by the choice of q, and m is coprime to 30
because n is.

So the program is correct if, when counting starts, the bit of n is set exactly when n is not of
that form (with the pattern primes and the number 1 treated as below).

**Lemma 2b (the list of sieving primes is complete) [A, T].** `primes_upto(L)` (lines 972-982)
returns exactly the primes up to L.

*Proof.* It is the plain sieve of Eratosthenes on an array of L + 1 flags. Only entries i * k
with k >= i >= 2 are ever cleared, so no prime is cleared. A composite c <= L has a smallest prime
factor i with i^2 <= c, so i <= isqrt(L) and the loop reaches i; the flag of i is still set
(i is prime), so the slice i*i, i*i + i, ... is cleared, and it contains c = i * (c/i) because
c/i >= i. This relies on NumPy's slice assignment doing what it says. Evidence: equal to an
independent sieve up to 4 * 10^6, and the right number of primes (1,951,957) up to
isqrt(10^15) = 31,622,776 (component test C6). The host then removes 2, 3, 5 and the pattern
primes: the pattern groups are the consecutive primes from 7 on, in order, so "larger than the
largest pattern prime" removes exactly those. It splits the rest at the cut-off (lines 1257-1263).
`large` is an integer (lines 1238-1250), so every remaining prime p satisfies exactly one of
p < large and p >= large and is in exactly one of the two classes. (This needs the integer check:
with a NaN cut-off both comparisons are false and every prime would be dropped. That was possible
up to release 76067142da67bc0b and is refused since; test T09.)

**Lemma 3 (largest gaps) [M].** Among any w consecutive integers at most floor(8w/30) + 2 are
coprime to 30. There are 5,760 residues coprime to 30030 = 2*3*5*7*11*13, consecutive ones are at
most 22 apart, and among any w consecutive integers at most floor(5760 w / 30030) + 7 are coprime
to 30030. Starting from any integer coprime to 30, at most 4 steps along the integers coprime to
30 reach one that is also coprime to 7, 11 and 13, at a distance of at most 18.
All of this is periodic, so finitely many cases cover everything; component test C5 checks them
exhaustively and fails if any of these numbers is exceeded.

## 4. Division by a prime without dividing

**Lemma 4 [A, M].** Let 2 <= p <= 2^31, inv = floor(2^32 / p), and x any 32-bit value. Let
q' = floor(x * inv / 2^32) (the upper half of the 64-bit product). Then q' is floor(x/p) or
floor(x/p) - 1, and x - q' * p lies in [0, 2p) and fits in 32 bits. Hence `div_inv` and `mod_inv`
(lines 283-290), which correct once, return floor(x/p) and x mod p.

*Proof.* 2^32/p - 1 < inv <= 2^32/p gives x/p - x/2^32 <= x * inv / 2^32 <= x/p (with equality
on the left only for x = 0), and x < 2^32, so x * inv / 2^32 lies in (x/p - 1, x/p]. Its floor is
therefore at least floor(x/p) - 1 and at most floor(x/p). Then 0 <= x - q'p < 2p <= 2^32.
Machine checks (component test C2): the real device functions for 1.19 million boundary and
random (x, p) pairs against exact host integers, and for every 32-bit x for 69 divisors (all
pattern periods, threshold primes, the largest primes that can be medium, 2^31 - 1 and 2^31)
against the device's own integer division.

## 5. The three ways bits are cleared

### 5.1 Pattern primes (lines 623-679, lines 985-1018)

**Lemma 5 [A, M].** After phase a, bit i of the chunk is set if and only if the number it stands
for is divisible by no pattern prime.

*Proof.* For a group (a, b, c) let Q = abc. Whether 30u + W[k] is divisible by a, b or c depends
only on u mod Q, so the "not divisible" bit pattern over global bit indices repeats with period
P = 8Q. The host builds exactly this pattern plus 64 spare bits (lines 985-1018); component test C3
compares every bit of every table with direct division [M]. Chunk bit i has global index Gb + i,
so it must equal pattern bit (Gb + i) mod P. Thread t writes words t, t + T, t + 2T, ...; for
word w it needs the 32 pattern bits from offset x = (Gb + 32w) mod P. The kernel computes
(Gb mod P) once per group with a 64-bit remainder, adds 32t and reduces with `mod_inv`
(valid by Lemma 4: P <= 8 * 97 * 101 * 103 < 2^31 and (Gb mod P) + 32 * 1023 < 2^32), then
advances by (32T) mod P per word with one conditional subtraction (both terms are below P). The
step (32T) mod P and the number of groups come from the host, which builds them for the same T
and the same group list that the kernel is launched with (lines 1266-1295, lines 1301-1312). The
two table words read hold bits 32 * floor(x/32) .. 32 * floor(x/32) + 63, at most bit P + 62,
inside the table of P + 64 bits. The first group assigns, later groups AND. Every word of the
chunk is written by exactly one thread, so there is no concurrent access, and the barrier after
the call (lines 748-756) orders it before all clearing.

A pattern clears its own primes too (the number q is divisible by q). The host adds them back
(lines 1320-1321).

### 5.2 Medium primes (lines 514-526, lines 532-539, lines 548-581, lines 758-803)

**Lemma 6 (starting point) [A, M].** For a medium prime p and a chunk starting at lo, `setup`
returns false exactly when p^2 >= lo + SPAN; otherwise it returns d0 and m30 with
lo + d0 = p * m, where m is the smallest integer m >= p with p * m >= lo, and m30 = m mod 30.

*Proof.* `prep` stores (batch_lo + p - 1) mod p = (batch_lo - 1) mod p in every prime's record,
with an exact 64-bit remainder, once per batch (lines 532-539). In `setup`, rbk + boff is congruent to lo - 1
mod p and is below p + batch_span < 2^32 (guard, lines 1283-1285), so by Lemma 4
r = (lo - 1) mod p and d0 = p - 1 - r = (-lo) mod p: lo + d0 is the first multiple of p at or
after lo. If p^2 lies inside the chunk the function returns d0 = p^2 - lo and m = p instead. If
p^2 < lo then the first multiple at or after lo has m >= lo/p > p. When the flag `all` is set,
lo >= (largest medium prime)^2, so the tests on p^2 may be skipped. For m30: p * m = lo + d0 is
congruent to d0 mod 30 because 30 divides lo, so m = d0 * p^-1 mod 30, and p^-1 = p^3 mod 30
because p^4 = 1 mod 30 for p coprime to 30; d0 < p and the factor is at most 29, so the product
fits in 32 bits (guard, lines 1110-1131). Unused slots hold 0xFFFFFFFF and are rejected in both
branches (the square of that marker is computed in unsigned 64 bits, where it does not wrap). Component test C4 runs the real device function on 135,240 (chunk, prime) cases up to
10^15 against exact integers [M for those cases, T in general].

**Lemma 7 (every item type clears exactly the right set) [A].** If `setup` returned true for
prime p, the item's code clears exactly the bits of the numbers p * m' in the chunk with m' >= m
and m' coprime to 30.

*Proof.* The multipliers m' >= m coprime to 30 fall into 8 "runs", one per wheel residue W[r]:
the first of run r is m + delta with delta = (W[r] - m30) mod 30 in [0, 29], and the others
follow in steps of 30. Its number is at offset d0 + p * delta, bit
j = floor(4 (d0 + p * delta) / 15) by Lemma 1, and the following ones are 8p bits apart. The
32-bit product is safe because d0 < max(SPAN, p) and 4 * (max(SPAN, p) + 29p) < 2^32
(guard, lines 1110-1131). The same guard gives p < 2^32 / 120 and j < 2^32 / 15, which the cases
below use to show that no later 32-bit sum wraps: a wrapped word index could otherwise fall
back inside the chunk.

- Type 3, "runs" (lines 790-795), and type 2, "quad" (lines 786-789), both through `run_start`,
  `run_rounds` and `mark_run` (lines 548-581): a lane handles positions
  j, j + 8p, j + 16p, j + 24p and moves each by p words (= 32p bits) per round, so it visits
  j + 8p * k for every k < 4 * rounds. rounds = floor((floor(SEG_BITS / (8 p0)) + 4) / 4), so
  4 * rounds >= floor(SEG_BITS / (8 p0)) + 1 >= floor(SEG_BITS / (8p)) + 1, which is at least the
  number of k with j + 8pk < SEG_BITS (it can be exactly that number; p0 is the smallest prime
  of the item, lane 0, as the layout is ascending: component test C6 [M]). Positions past the
  chunk are skipped by the test w < SEG_WORDS, and that test is sound because no index wraps:
  j + 24p < 2^32 / 15 + 2^32 / 5, and a word index grows by at most
  rounds * p <= (SEG_WORDS / p0 + 1) * p < 10 * SEG_WORDS + p, far below 2^32 (SEG_WORDS < 2^24,
  lines 858-865). The factor 10 is a property of the primes: an item holds 4 or 32 consecutive
  primes, and among any 32 consecutive primes from 17 to isqrt(10^15) the largest is below 10
  times the smallest (component test C6 [M]; the largest ratio is 163/17). In type 3 a lane
  does all 8 runs of its prime; in type 2 eight lanes share a prime, one run each.
- Type 1, "shared" (lines 583-601): one prime per warp. For each run, with first bit j0, and
  each of 4 phases j = j0 + 8p * c, c = 0..3, lane s clears bit (j mod 32) of words
  (j >> 5) + p * s + 32p * t, that is positions j + 32p * (s + 32t): all multiples of the run
  again. The trip count floor((SEG_WORDS - 1) / (32p)) + 1 covers every word below SEG_WORDS,
  and the largest word index reached, below 2^32 / 120 + 63p + SEG_WORDS, does not wrap.
- Type 4, "walk" (lines 603-621, called at lines 796-800): the lane starts at the first
  multiplier >= m coprime to 30 (distance from WALK_TAB, lines 253-270, component test C1 [M]) and
  steps through the wheel gaps, clearing bit floor(4d/15) while the offset d is below SPAN (a
  step adds at most 6p to a d below SPAN, inside 32 bits by the guard). The multipliers whose
  multiples lie in the chunk are among at most floor(SPAN/p) + 1 consecutive integers, so by
  Lemma 3 at most floor(8 (floor(SPAN/p) + 1) / 30) + 2 of them are coprime to 30, which is the
  trip count (taken for p0 <= p). Component test C5 confirms the bound has no slack to spare
  but is never exceeded [M].

In all types a lane whose `setup` returned false gets a start position past the end and clears
nothing. All clearing uses `atomicAnd`, see section 7.

**Lemma 7b (every medium prime is handled exactly once per chunk) [A, M].** `build_items`
(lines 1021-1088) walks the ascending list of medium primes once and cuts it into items of 1, 4
or 32 consecutive primes (the last item padded with the unused-slot marker), so every prime is
in exactly one item and the first slot of an item holds its smallest prime. Every item is put in
exactly one warp's column of the table; columns are padded with 0, the end marker. In the kernel
(lines 763-782) each warp reads its own column from the top until the end marker, so every item
is executed by exactly one warp. Inside an item the lanes map onto its prime slots as: all 32
lanes on the single prime (type 1); lane/8 selects one of 4 primes and lane mod 8 one of its 8
runs (type 2); one prime per lane (types 3 and 4). So each (prime, run) pair has exactly one
owner. The record a lane reads, slot idx + lane at most, exists because the last item is padded
to its full size. An item is skipped as a whole only when its smallest prime's square is beyond the chunk,
which then holds for all its primes. Component test C6 checks the table for 72 settings:
every prime in exactly one item, type by threshold, smallest prime first, padding only at the
end, nothing after an end marker.

### 5.3 Large primes (lines 301-308, lines 324-371, lines 381-427, lines 435-488, lines 681-699)

Each large prime p keeps a 64-bit state: m (43 bits), dm (5 bits), wi (16 bits; called `pos`
in the source). The large primes are in ascending order, thread k of the bucket kernels owns
prime k, and both kernels are launched with the same number of blocks and threads
(lines 1301-1312), so a prime has the same block and thread in both. A thread beyond the end of the
list is switched off: it stores and counts nothing, and reads no state in `bucket_scatter`.

**Invariant I.** When the kernels of a batch starting at batch_lo run, for every large prime p:
m is the smallest integer with m >= p, m coprime to 30 and p * m >= batch_lo; m + dm is the
smallest integer >= m that is coprime to 30030; wi is the position of (m + dm) mod 30030 among
the 5,760 residues coprime to 30030.

**Lemma 8 [A].** Invariant I holds for every batch, and in each batch `bucket_scatter` stores,
for every large prime p, exactly the bit positions of the numbers p * m' that lie in the batch
with m' >= p and m' coprime to 30030, each in the bucket of the chunk it lies in.

*Proof.* Initially (lines 1186-1195) m = p, batch_lo = 0. A large prime is larger than 13, so p is
coprime to 30030, dm = 0 and wi is p's position: I holds.

Assume I for a batch. `bucket_scatter` (lines 435-488) takes m and d = p * m - batch_lo
(not negative by I). While d < batch_span it stores the hit unless m is divisible by 7, 11 or 13
(three counters that follow m mod 7, 11, 13), then moves to the next multiplier coprime to 30.
The multipliers whose multiples lie in the batch are among at most floor(batch_span / p) + 1
consecutive integers, so by Lemma 3 at most floor(8 * batch_span / (30p)) + 3 of them are
coprime to 30. The loop count floor(8 * batch_span / (30 p0)) + 9 is therefore enough for every
prime of the warp (p >= p0: lane 0 holds the warp's smallest prime because the list is
ascending), so afterwards m is the first multiplier coprime to 30 with p * m >= batch_lo +
batch_span, the start of the next batch: the first part of I. At most 4 further steps give dm
(Lemma 3), and wi is looked up from (m + dm) mod 30030. If p * m was already beyond the batch,
nothing is stored and the state is left alone, which is I for the next batch as well. The stored
value is floor(4 (d - s * SPAN) / 15) for chunk s = floor(d / SPAN): the bit in that chunk by
Lemma 1, and below SEG_BITS. The product 4 * (d - s * SPAN) fits in 32 bits because SPAN < 2^30
(refused otherwise, lines 858-865). No offset overflows: d < batch_span before a step and a
step adds at most 22p (6p here), and batch_span + 22p < 2^32 (guard, lines 1163-1173). The
multiplier stays below 2^43. The bucket kernels always walk a whole batch_span, also in the last
batch when fewer chunks are sieved, so the state ends at the first multiplier at or beyond
E = (start of the last batch) + batch_span. The last batch starts at a chunk below n_segs, and
(n_segs - 1) * SPAN < N because the last chunk contains a bit below g_end, so E < N + batch_span.
The stored multiplier is therefore below (N + batch_span)/p + 7, and the guard requires
(N + batch_span)/p + 64 < 2^43 for the smallest large prime.

**Lemma 9 (the buckets are laid out exactly) [A].** `bucket_count` counts, for every block of
primes and every chunk, exactly the hits the same block of `bucket_scatter` will store for that
chunk, and `bucket_scan` turns the counts into disjoint ranges.

*Proof.* `bucket_count` (lines 324-371) starts at m + dm and steps through the gap table of
the 30030 wheel, so it visits exactly the multipliers >= m coprime to 30030 whose multiples lie
in the batch: by I there is none between m and m + dm, and "coprime to 30 and to 7, 11, 13" is
"coprime to 30030". These are the hits scatter stores. Its loop count is the smaller of two
valid bounds: floor(8 * batch_span / (30 p0)) + 9, as in Lemma 8 (multipliers coprime to 30030
are coprime to 30), and floor(5760 * batch_span / (30030 p0)) + 34, which covers the at most
floor(5760 * batch_span / (30030 p)) + 8 multipliers coprime to 30030 among
floor(batch_span / p) + 1 consecutive integers (Lemma 3). `bucket_scan` (lines 381-427) forms, for chunk s, the running total over
the blocks of primes and, across chunks, the running total of the chunk sums. So block b's hits
for chunk s get the range starting at seg_start[s] + offs[b][s] of length cnt[b][s]; these
ranges are disjoint and tile [seg_start[s], seg_start[s + 1]). In scatter each store takes its
slot with an atomic increment of the block's own counter for that chunk, so no two stores share a
slot and every slot of the range is filled. The buffer holds
sum over p of (floor(8 * batch_span / (30p)) + 8) entries, at least the number of hits by
Lemma 3.

**Lemma 10 [A].** After phase b (lines 681-699, called at lines 748-756) of a chunk, the bits
of all numbers p * m' in the chunk (p large, m' >= p, m' coprime to 30030) are cleared, and
phase b clears nothing else. Immediate from Lemmas 8 and 9: block c of the sieve launch is chunk
c of the batch (the host sets the batch's first chunk and first number together before the
launches, lines 1301-1312, and the kernel adds the block index, lines 732-746), the chunk's bucket
is exactly [seg_start[c], seg_start[c + 1]), and thread t takes entries t, t + T, ...

Multiples p * m' with m' divisible by 7, 11 or 13 are not stored. They are multiples of a prime
of the first pattern group, which is always in use (lines 1257-1263: at least one group), so Lemma 5
clears them.

## 6. Counting (lines 701-715, lines 805-816, lines 1134-1146, lines 1320-1321)

**Lemma 11 [A].** When phase d starts, the bit of a number n in the chunk with n < N
(n coprime to 30, n > 1) is set if and only if n is a prime that is not a pattern prime.
(Numbers at or above N in the last chunk may keep their bit although they are composite; Lemma
12 does not count them.)

*Proof.* If n is a prime and not a pattern prime, no pattern clears it (Lemma 5) and it is not
q * m with m >= q >= 7 (Lemmas 7, 10 clear only such products). If n is a pattern prime Lemma 5
clears it. If n is composite, Lemma 2 gives n = q * m with q its smallest prime factor. If q is a
pattern prime, Lemma 5 clears n. If q is medium: q^2 <= n < lo + SPAN, so `setup` returned true,
and m >= q with q * m >= lo means m is at least the starting multiplier of Lemma 6, so Lemma 7
clears n. If q is large: every prime factor of m is at least q, which is larger than 13, so m
is coprime to 30030 and Lemma 10 clears n.

**Lemma 12 [A].** g_end = 8 * floor(N/30) + #{r in W : r < N mod 30} is the number of global
bits that stand for numbers below N; the chunks 0 .. n_segs - 1 with n_segs = ceil(g_end /
SEG_BITS) contain all of them; phase d counts, in every chunk, the set bits with global index
below g_end, except the bit of the number 1 (global bit 0). Each block adds its count to a
64-bit total, which the host sets to zero before the first launch (lines 1266-1295), with an
atomic add.

*Proof.* Numbers below N consist of floor(N/30) full blocks of 30, with 8 bits each, and the
residues r < N mod 30 of the next block; bits are numbered in increasing order of the numbers, so
the numbers below N are exactly the global bits 0 .. g_end - 1. In a chunk, `valid` is the number
of its bits below g_end (at most SEG_BITS); thread t takes words t, t + T, ... while the word
starts below `valid`, masks the last partial word to its low `valid - 32w` bits, and clears bit 0
of word 0 of chunk 0. So every valid bit is counted by exactly one thread. The 32 lanes of a warp
are summed with shuffles, lane 0 of every warp adds its warp's sum to a per-block counter with an
atomic add, and after a barrier thread 0 adds the block's sum to the total. The host launches
each chunk index 0 .. n_segs - 1 exactly once (lines 1301-1312) and reads the total after a full
synchronise.

**Conclusion.** The total from the GPU is the number of primes below N other than 2, 3, 5 and
the pattern primes. The host adds 1 for each of 2, 3, 5 below N and the number of pattern primes
below N (lines 1320-1321). For N <= 2 the function returns 0 before doing anything
(lines 1238-1250). This is the claim.

## 7. Concurrency

- Phase a: every chunk word is written by one thread only.
- Phases b and c: bits are cleared with `atomicAnd`. Clearing is the only operation, it is
  idempotent and commutative, so the final chunk does not depend on the order or interleaving of
  threads. Barriers (`__syncthreads`) separate a, b, c and d, so no thread counts before all
  clearing has finished and none clears before the chunk is initialised.
- The chunk lives in the block's shared memory; blocks do not share it.
- Bucket kernels: per-chunk counters in shared memory are changed only with `atomicAdd`; each
  bucket slot is written once (Lemma 9); the count, offset and start arrays are written at
  disjoint indices. A prime's state is written only by `bucket_scatter`, and there it is read and
  written only by the prime's own thread; `bucket_count` only reads states. (Up to release
  76067142da67bc0b the switched-off threads of `bucket_scatter` also read the last prime's state
  while its owner might be writing it. The value was never used, so no result depended on it,
  but it was an unsynchronised access; it was removed.)
- `prep` (lines 532-539) writes one word of each medium prime's record, each thread its own record,
  and runs before the batch's sieve kernel and after the previous batch's.
- Kernels are launched on one stream from one host thread, so they run in launch order
  (lines 1301-1312); arguments passed by reference are copied when a launch is queued.
- The order of entries inside a bucket can differ from run to run. It does not matter, because
  applying a bucket is order-independent. Test T10 confirms that the final bitmaps are identical
  from run to run [T].

Evidence beyond the argument: compute-sanitizer racecheck, memcheck, initcheck and synccheck
runs (test T07) [T]. Racecheck looks at shared memory only, so it says nothing about the global
arrays of the bucket kernels; for those the argument above is all there is.

## 8. Integer ranges

Every place where a value could exceed its type is guarded on the host before any kernel runs;
the list, with the numbers for N = 10^15, is in SUPPORTED_RANGE.md. In short: a chunk spans fewer
than 2^30 numbers (lines 858-865; long before that limit the GPU refuses the shared memory,
lines 913-917); numbers, bit indices and multiples are below 2^63 with a wide margin for
N <= 10^15, and the only larger 64-bit value, the square of the unused-slot marker, is unsigned
and below 2^64; offsets inside a batch are below
2^32 because batch_span + 22p < 2^32 (large primes) and batch_span + p < 2^32 (medium primes);
4 * (max(SPAN, p) + 29p) < 2^32 for medium primes; multipliers are below 2^43; at most 2^18
prime slots fit the work-item table. Settings that would break one of these are refused with a
SettingsError; they are not silently mis-computed.

## 9. Assumptions

The argument assumes the following without proof.

1. The compiler and the hardware are correct. NVRTC is assumed to compile the kernel text to
   machine code with the meaning of the source, and the GPU and its (non-ECC) memory are assumed
   to execute it without faults. The only support for this is that every test in this package
   runs the compiled code.
2. CUDA behaves as documented. This covers atomics, barriers, warp shuffles with all 32 lanes
   present, launch ordering on one stream and the copying of launch arguments, as well as the
   built-in functions `__umulhi`, `__funnelshift_r` and `__popc`, the device's own 64-bit
   division and remainder, and the field order of `uint4` (x, y, z, w = the four words of a
   record in memory order).
3. Python, NumPy and PyTorch do what their documentation says (exact integers, array
   operations, slice assignment, memory copies to and from the GPU), and
   `torch.cuda.synchronize()` waits for the kernels this program launches through the CUDA
   driver on the default stream.
4. The host is little-endian. Tables are built as bytes or 64-bit values on the host and read as
   32-bit words, bytes or 16-bit values on the GPU. Every platform CUDA supports today is
   little-endian, and the pattern test C3 would not notice a wrong byte order by itself.
5. The argument itself is free of errors. It has not been machine-checked, and nobody other
   than the author has reviewed it (section 0). The bitmap oracle (T05), which compares every
   bit of whole runs with a CPU sieve, and the residue-class sums (T16), which split the count
   of whole runs into 32 separately checked parts, were added because an argument of this kind
   can contain a mistake.
6. The argument holds on the untested part of the range. It covers every N up to 10^15, but
   complete runs were checked only at the bounds listed in the test summary. Between and beyond
   those bounds the evidence consists of the argument and the windowed bitmap checks.

## 10. Source map

| Label | Lines | What |
|---|---|---|
| wheel | 253-270 | wheel constants, wres, wgap, WALK_TAB |
| divinv | 283-290 | div_inv and mod_inv |
| nxt_layout | 301-308 | description of the per-prime bucket state |
| bucket_count | 324-371 | bucket_count kernel |
| bucket_scan | 381-427 | bucket_scan kernel |
| bucket_scatter | 435-488 | bucket_scatter kernel |
| setup | 514-526 | setup(): where a medium prime starts in a chunk |
| prep | 532-539 | prep kernel |
| sieve_head | 732-746 | sieve kernel: which chunk a block is |
| sieve_a | 623-679 | stamp_patterns(): sieve phase a, pattern stamp |
| sieve_b | 681-699 | apply_bucket(): sieve phase b, apply the bucket |
| sieve_phases | 748-756 | sieve kernel: phases a and b and the barrier after each |
| sieve_c | 758-803 | sieve kernel, phase c: medium primes |
| item_loop | 763-782 | sieve kernel: a warp works through its column of items |
| item_shared | 583-601 | mark_shared(): item type 1 (one prime per warp) |
| run_helpers | 548-581 | run_start(), run_rounds(), mark_run(): one run of a prime |
| item_quad | 786-789 | item type 2 (four primes per warp) |
| item_runs | 790-795 | item type 3 (32 primes per warp, by runs) |
| item_walk | 603-621 | mark_walk(): item type 4 (32 primes per warp, walking) |
| item_walk_call | 796-800 | item type 4: trip count and call |
| count_survivors | 701-715 | count_survivors(): a thread's share of the count |
| sieve_d | 805-816 | sieve kernel, phase d: count |
| gpu_checks | 858-865 | Gpu: chunk and thread checks |
| shmem_check | 913-917 | Gpu: shared-memory request and refusal |
| primes_upto | 972-982 | primes_upto |
| patterns | 985-1018 | presieve_patterns |
| build_items | 1021-1088 | build_items |
| n_checks | 1238-1250 | count_primes: argument checks and N <= 2 |
| classes | 1257-1263 | count_primes: prime classes |
| records | 1110-1131 | _medium_tables: per-prime records and the medium-prime guard |
| g_end | 1134-1146 | _plan_batches: number of wheel bits below N, chunks, batch size |
| bucket_guards | 1163-1173 | _bucket_tables: bucket guards |
| nxt_init | 1186-1195 | _bucket_tables: initial bucket state and buffer sizes |
| batch_guard | 1283-1285 | count_primes: batch guard for medium primes |
| launch_args | 1266-1295 | count_primes: tables, the zeroed total and the kernel arguments |
| main_loop | 1301-1312 | count_primes: the loop over batches |
| final_sum | 1320-1321 | count_primes: final sum |
| parse_limit | 1324-1343 | parse_limit |
