// Layer probe: one compute-bound kernel, the same source on both sides.
// Purpose: measure whether a kernel runs slower when the GPU is reached from the Linux container
// (Docker Desktop, WSL2) than when it is reached natively from Windows.  It is not a sieve and
// shares no code with gpu_sieve5.py or CUDASieve; it only has the same kind of work: integer
// arithmetic and atomic writes into 16 KB of shared memory, then a population count.
// The sum it returns is deterministic, so both sides can be checked to have done the same work.
extern "C" __global__ void probe(unsigned long long *sum, unsigned int seed, unsigned int rounds)
{
    extern __shared__ unsigned int s[];
    const unsigned int WORDS = 4096u, BITS = WORDS * 32u;
    unsigned int local = 0;
    for (unsigned int r = 0; r < rounds; r++) {
        for (unsigned int i = threadIdx.x; i < WORDS; i += blockDim.x) s[i] = 0;
        __syncthreads();
        for (unsigned int k = 0; k < 4u; k++) {
            unsigned int p = 2u * (threadIdx.x * 4u + k + r % 16u) + 7u;
            for (unsigned int j = (seed + blockIdx.x * 977u + r * 131u) % p; j < BITS; j += p)
                atomicOr(&s[j >> 5], 1u << (j & 31u));
        }
        __syncthreads();
        for (unsigned int i = threadIdx.x; i < WORDS; i += blockDim.x) local += __popc(s[i]);
        __syncthreads();
    }
    atomicAdd(sum, (unsigned long long)local);
}

// Second probe: what CUDASieve's small sieve does once or twice per block besides sieving:
// an atomic add to a counter.  CUDASieve keeps its counters in host memory that is mapped into the
// GPU's address space (cudaHostAllocMapped), so the probe is run with the counter in device memory
// and with the counter in mapped host memory.  256 threads per block, one add per block, like CUDASieve.
extern "C" __global__ void probe_atomic(unsigned long long *counter)
{
    if (threadIdx.x == 0) atomicAdd(counter, 1ull);
}
