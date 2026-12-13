// Timing harness for CUDASieve's documented library call CudaSieve::countPrimes(top).
// Not part of CUDASieve and changes nothing in it; it is linked against libcudasieve.a the same way
// the project's own samples are (see the "samples" rule in its makefile).
//
// Usage: bench_api <top> <runs>
// One warm-up call first (creates the CUDA context), then <runs> timed calls.
// Each timed line:  API|<top>|<count>|<seconds>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>

#include "CUDASieve/cudasieve.hpp"

int main(int argc, char *argv[])
{
    if (argc < 3) { fprintf(stderr, "usage: bench_api <top> <runs>\n"); return 2; }
    uint64_t top = strtoull(argv[1], nullptr, 10);
    int runs = atoi(argv[2]);

    uint64_t warm = CudaSieve::countPrimes((uint64_t)1000000000);
    printf("APIWARM|1000000000|%" PRIu64 "|0\n", warm);
    fflush(stdout);

    for (int i = 0; i < runs; i++) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t count = CudaSieve::countPrimes(top);
        auto t1 = std::chrono::steady_clock::now();
        printf("API|%" PRIu64 "|%" PRIu64 "|%.6f\n", top, count, std::chrono::duration<double>(t1 - t0).count());
        fflush(stdout);
    }
    return 0;
}
