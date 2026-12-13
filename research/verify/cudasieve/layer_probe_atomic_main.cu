// Container side of the atomic-counter probe (see layer_probe_kernel.cu).
// Usage: layer_probe_atomic <launches> <blocks>
// Output: "ATOMIC|<device|mapped>|<launch>|<seconds>|<counter>" per timed launch.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "layer_probe_kernel.cu"

int main(int argc, char *argv[])
{
    int launches = atoi(argv[1]);
    int blocks = atoi(argv[2]);
    unsigned long long *d_dev = nullptr, *h_map = nullptr, *d_map = nullptr, value = 0;
    cudaSetDeviceFlags(cudaDeviceMapHost);
    cudaMalloc(&d_dev, 8);
    cudaHostAlloc((void **)&h_map, 8, cudaHostAllocMapped);
    cudaHostGetDevicePointer((void **)&d_map, (void *)h_map, 0);
    for (int kind = 0; kind < 2; kind++) {
        unsigned long long *p = kind ? d_map : d_dev;
        for (int i = -1; i < launches; i++) {                 // launch -1 is the warm-up
            if (kind) *h_map = 0; else cudaMemset(d_dev, 0, 8);
            cudaDeviceSynchronize();
            auto t0 = std::chrono::steady_clock::now();
            probe_atomic<<<blocks, 256>>>(p);
            cudaError_t e = cudaDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();
            if (e != cudaSuccess) { printf("PROBEFAIL|%d|%s\n", i, cudaGetErrorString(e)); return 1; }
            if (kind) value = *h_map; else cudaMemcpy(&value, d_dev, 8, cudaMemcpyDeviceToHost);
            if (i >= 0) printf("ATOMIC|%s|%d|%.6f|%llu\n", kind ? "mapped" : "device", i, std::chrono::duration<double>(t1 - t0).count(), value);
        }
    }
    return 0;
}
