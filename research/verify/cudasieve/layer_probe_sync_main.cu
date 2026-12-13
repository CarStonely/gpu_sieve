// Container side of the launch-and-wait probe (see benchmarks/layer_probe_sync.py).
// Usage: layer_probe_sync <rounds>
// Pattern "single": one tiny launch, then wait for the GPU.
// Pattern "round":  wait, two tiny launches, wait, one tiny launch -- the shape of one iteration of
//                   CUDASieve's loop above 2^40 (launch.cu, BigSieve::launchLoop), with empty work.
// Output: "SYNC|<pattern>|<rounds>|<seconds>|<counter>"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "layer_probe_kernel.cu"

int main(int argc, char *argv[])
{
    int rounds = atoi(argv[1]);
    unsigned long long *d = nullptr, value = 0;
    cudaMalloc(&d, 8);
    for (int pattern = 0; pattern < 2; pattern++) {
        for (int rep = -1; rep < 3; rep++) {                      // rep -1 is the warm-up
            cudaMemset(d, 0, 8);
            cudaDeviceSynchronize();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < rounds; i++) {
                if (pattern == 0) {
                    probe_atomic<<<1, 256>>>(d);
                    cudaDeviceSynchronize();
                } else {
                    cudaDeviceSynchronize();
                    probe_atomic<<<1, 256>>>(d);
                    probe_atomic<<<1, 256>>>(d);
                    cudaDeviceSynchronize();
                    probe_atomic<<<1, 256>>>(d);
                }
            }
            cudaDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();
            cudaMemcpy(&value, d, 8, cudaMemcpyDeviceToHost);
            if (rep >= 0) printf("SYNC|%s|%d|%.6f|%llu\n", pattern ? "round" : "single", rounds, std::chrono::duration<double>(t1 - t0).count(), value);
        }
    }
    return 0;
}
