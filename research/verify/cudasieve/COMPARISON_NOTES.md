# Comparison with CUDASieve

CUDASieve (github.com/curtisseizert/CUDASieve, GPL-3.0) was run at commit
`53433f46b759b5c5cc31f7979ac510203354d489` (18 December 2022, the newest) on the same RTX 3070 Ti on
7 December 2026. No CUDASieve code was copied into gpu_sieve5.py or into this package.

## Build and execution

CUDASieve supports Linux only (a request for a Windows version has been open on its issue tracker
since 2018). It was therefore built unmodified in a Linux container (`cudasieve/Dockerfile`:
Ubuntu 22.04, g++ 11.4, NVIDIA's CUDA compiler 12.8.93, which is the same compiler generation that
gpu_sieve5.py uses through PyTorch). The container reaches the GPU through Docker Desktop's WSL2
layer and the Windows driver, whereas gpu_sieve5.py runs natively on Windows.

Two build settings differ from a plain `make`. The GPU type is set to `sm_86`, as the makefile's
header instructs (its default list stops at GTX 10-series cards), and `make obj/` is run first,
because the makefile compiles `obj/main.o` before it creates the `obj/` folder. Removing the
makefile's two extra compiler options made no measurable difference
(`results/cudasieve_flags_check.txt`).

The program was run with `-s` (silent). Without `-s` it draws a progress line by spinning on a
counter, and in this container that loop never ended (it remained at "99% complete" for minutes
after the GPU had gone idle). The sieve-only time that the program would print is therefore not
available, and both clocks below are wall clocks measured from outside.

CUDASieve counts the primes in [bottom, top] with both ends included. None of the timed bounds is
prime, so its answer and the "primes below N" of gpu_sieve5.py are the same number.

## Correctness of CUDASieve in this setting

43 of 43 check ranges matched primecount (`results/cudasieve_verify.csv`). The ranges were powers
of ten up to 10^12, tops around 2^40 (where CUDASieve switches between its two sieves), prime and
neighbouring tops, 8 random tops and 12 random ranges.

All 10 timed runs at 10^12 were correct, and 5 of 6 runs at 10^13 were correct. One run at 10^13
returned 150,187,242,774 where the correct value is 346,065,536,839. It ended after 436 s (a
correct run takes about 1,190 s) and printed only that number without an error; its exit code was
not recorded. Windows logged an NVIDIA driver error ("Error occurred on GPUID: 100", event 153) at
17:44:46, within two seconds of the end of that run. The count is the number of primes up to
4,209,722,261,449, which is about where the sieve would have been after 436 s. The likely
explanation is that the GPU context was lost and that CUDASieve, which does not check CUDA error
codes on this path, printed what it had counted so far. The cause of the driver error (CUDASieve's
workload, the Docker GPU layer, or another program on the desktop) was not determined. It is the
only driver error in the Windows log on the day on which the release tests and timings of
gpu_sieve5.py ran, and two further CUDASieve runs at 10^13 afterwards were correct with no new
event (`results/cudasieve_repeat_run.log`).

## Interpretation of the timings

The GPU was fully loaded while CUDASieve ran, at 2055 MHz, 100 % utilisation and about 178 W
(`results/cudasieve_gpu_load.txt`).

The desktop was not idle during this session (a chat program was decoding video for part of it).
gpu_sieve5.py was therefore timed again in the same session, before and after CUDASieve. Those
figures are the ones in the table. They are a little slower and noisier than the idle-machine
figures of T12 (0.95 s against 0.865 s at 10^12, and 11.2 to 13.4 s against 11.2 s at 10^13).

To estimate how much the container layer slows CUDASieve down, three probes ran the same kernel
source natively on Windows and in the container (`benchmarks/layer_probe*.py`). A compute-bound
shared-memory kernel took 0.441 s per launch natively and 0.457 s in the container (45 launches
each; one of three rounds was disturbed by other desktop load). An atomic add to a counter in
mapped host memory, which CUDASieve performs for every block, cost 0.65 and 0.64 microseconds. A
round of three tiny launches with two waits, which is the shape of CUDASieve's loop above 2^40,
cost 53 and 63 microseconds, or about 33 s of the roughly 1,190 s at 10^13. The container
therefore accounts for a few percent of the running time and does not explain the size of the gap.

Windows was not compared with a native Linux installation, since both sides of every probe use
the Windows driver. CUDASieve's README reports, for a GTX 1080 under Linux in 2016, 12.3 s for
0..10^12 and 32.7 ms per 2^30 above 2^40 (which would be roughly 280 s for 0..10^13). On this
newer card it was about 2.4 times slower than the first figure and about 4.3 times slower than the
second. The reason was not established. Candidates are the Windows driver path, changes in the
code or compiler since 2016, and the newer GPU architecture, and a native Linux installation on
this PC would be needed to separate them. The README figures come from other hardware and are
quoted only as context.

On this PC as configured, CUDASieve needed about 29 s at 10^12 and about 1,190 s at
10^13, and gpu_sieve5.py needed about 1 s and 11 to 13 s. These figures do not describe CUDASieve
on a native Linux system, and a comparison with one other GPU sieve does not extend to GPU sieves
in general.
