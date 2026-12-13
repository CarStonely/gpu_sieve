# Test summary for release f9a26ec131d33507

| Test | Comparisons | Mismatches | Status |
|---|---|---|---|
| Negative controls: deliberately broken kernels must be caught | 8 | 0 | pass |
| T01 known values of pi(10^k), fresh processes | 60 | 0 | pass |
| T02 every bound 0..20,000 (and 0..10,000 for three other chunk sizes) | 50,022 | 0 | pass |
| T03 seeded random bounds against independent references | 1,348 | 0 | pass |
| T04 bounds around every structural boundary | 1,399 | 0 | pass |
| T05 bit-for-bit comparison of the GPU bitmap with a CPU sieve | 49,797 | 0 | pass |
| T05 (high range) windowed bitmap and count checks from 10^14 to 10^15 | 91 | 0 | pass |
| T06 same answer for every legal chunk size, thread count and setting | 9,208 | 0 | pass |
| T07 sanitizer, sizing run (one workload, four tools) | 4 | 0 | pass |
| T07 compute-sanitizer: memcheck, racecheck, initcheck, synccheck | 43 | 0 | pass |
| T08 component tests (wheel, division, patterns, start positions, loop bounds, dispatch, buckets) | 10 | 0 | pass |
| T09 exact parsing, refusals, supported range | 4,146 | 0 | pass |
| T10 identical results and bitmaps from run to run | 72 | 0 | pass |
| T11 soak run with resource monitoring | 10,591 | 0 | pass |
| T16 primes per residue class modulo 120 against an independent CPU sieve | 87,940 | 0 | pass |
| T17 creating and releasing the compiled kernels repeatedly, including error paths | 28 | 0 | pass |

Note from results/T16_published15_note.txt:

```
T16, stage published15 (classes modulo 4 at 10^15), on revision f9a26ec131d33507, 8 December 2026.

What is recorded: two rows in raw_results.csv, both passing.
    primes 4k+1 below 10^15: GPU 14922284735484, published (OEIS A091098) 14922284735484
    primes 4k+3 below 10^15: GPU 14922285687184, published (OEIS A091099) 14922285687184
With the prime 2 these add up to 29844570422669, the published value of pi(10^15).

What went wrong: the script exited with an error after writing those rows, so it wrote no summary
line and the two rows are not in the comparison count of TEST_SUMMARY.md. Its last step compares the
total with primecount, and primecount.exe did not start (Windows exit status 0xC0000142, "DLL
initialisation failed"). The traceback is in T16_published15_run.log. Run by hand afterwards,
`primecount 999999999999999` prints 29844570422669.

The duration in the log (44,196 s) is not the running time. The PC went to sleep at 03:07 and woke
at 14:40 (Windows System log, Kernel-Power events), 11 h 33 min, in the middle of this run; about
43 minutes were spent computing. The GPU run continued after the wake-up and its class counts are
the ones above. The failure to start primecount came 14 minutes after the wake-up and may be
related to it; that was not established.

The stage was not repeated. The plain run of `python gpu_sieve5.py 1e15` that followed
(full_run_1e15.txt) ran without interruption and returned the published count.
On this revision the comparison with the published counts by class modulo 4 was made at 10^15 only.
The comparisons at 10^10 .. 10^14 (stage "published") were made on the previous release
76067142da67bc0b and are listed among the runs on earlier revisions; on this revision 10^10, 10^11
and 10^12 are covered class by class modulo 120 against the CPU sieve (stage "full").
```

Runs on earlier revisions (kept for the record, not counted above):

- Negative controls: deliberately broken kernels must be caught: 24 comparisons, 1 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T01 known values of pi(10^k), fresh processes: 60 comparisons, 0 mismatches, revisions ['76067142da67bc0b']
- T02 every bound 0..20,000 (and 0..10,000 for three other chunk sizes): 100,044 comparisons, 0 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T03 seeded random bounds against independent references: 2,696 comparisons, 0 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T04 bounds around every structural boundary: 2,798 comparisons, 0 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T05 bit-for-bit comparison of the GPU bitmap with a CPU sieve: 99,606 comparisons, 0 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T05 (high range) windowed bitmap and count checks from 10^14 to 10^15: 182 comparisons, 0 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T06 same answer for every legal chunk size, thread count and setting: 18,416 comparisons, 0 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T07 sanitizer, sizing run (one workload, four tools): 4 comparisons, 0 mismatches, revisions ['76067142da67bc0b']
- T07 compute-sanitizer: memcheck, racecheck, initcheck, synccheck: 43 comparisons, 0 mismatches, revisions ['76067142da67bc0b']
- T08 component tests (wheel, division, patterns, start positions, loop bounds, dispatch, buckets): 20 comparisons, 0 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T09 exact parsing, refusals, supported range: 8,241 comparisons, 0 mismatches, revisions ['76067142da67bc0b', '9668b7acd637c69a']
- T10 identical results and bitmaps from run to run: 72 comparisons, 0 mismatches, revisions ['76067142da67bc0b']
- T11 soak run with resource monitoring: 11,492 comparisons, 0 mismatches, revisions ['76067142da67bc0b']
- T16 primes per residue class modulo 120 against an independent CPU sieve: 87,961 comparisons, 0 mismatches, revisions ['76067142da67bc0b']

The one mismatch among the earlier negative-control runs was an error in the test and did not involve the program. The control fed the division routine a deliberately wrong reciprocal but only tried inputs below 2^28, where the routine's correction step still repairs the result, so nothing was reported. The control was widened to all 2^32 inputs and then reported 2,770,738,300 wrong results, as it should. The first, failed attempt is kept in the log.

Earlier revisions: 76067142da67bc0b is the previous release, before the style clean-up of December 2026 (results/cleanup_notes.md says what changed; results/cleanup.diff is the full difference). 9668b7acd637c69a is the program before that release's own clean-up of comments and error messages; its compiled GPU code is byte-identical to that of 76067142da67bc0b (results/release_cubin_identity.txt, results/release_edit.diff).

Raw rows damaged: 0.
