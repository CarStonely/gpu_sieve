// Container side of the layer probe (see layer_probe_kernel.cu).
// Usage: layer_probe <launches> <rounds> <blocks>
// Output: one line "PROBE|<launch>|<seconds>" per timed launch, then "PROBESUM|<sum>".
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "layer_probe_kernel.cu"

int main(int argc, char *argv[])
{
    int launches = atoi(argv[1]);
    unsigned int rounds = (unsigned int)atoi(argv[2]);
    int blocks = atoi(argv[3]);
    unsigned long long *d_sum = nullptr, h_sum = 0;
    cudaMalloc(&d_sum, sizeof(h_sum));
    cudaMemset(d_sum, 0, sizeof(h_sum));
    probe<<<blocks, 256, 16384>>>(d_sum, 0u, 1u);              // warm-up, not timed
    cudaDeviceSynchronize();
    cudaMemset(d_sum, 0, sizeof(h_sum));
    cudaDeviceSynchronize();
    for (int i = 0; i < launches; i++) {
        auto t0 = std::chrono::steady_clock::now();
        probe<<<blocks, 256, 16384>>>(d_sum, (unsigned int)(i + 1), rounds);
        cudaError_t e = cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        if (e != cudaSuccess) { printf("PROBEFAIL|%d|%s\n", i, cudaGetErrorString(e)); return 1; }
        printf("PROBE|%d|%.6f\n", i, std::chrono::duration<double>(t1 - t0).count());
    }
    cudaMemcpy(&h_sum, d_sum, sizeof(h_sum), cudaMemcpyDeviceToHost);
    printf("PROBESUM|%llu\n", h_sum);
    return 0;
}
