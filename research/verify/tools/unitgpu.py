"""Device-level unit tests for T08: compile the program's own kernel source with extra test kernels
appended, so the device functions under test (div_inv, mod_inv, setup) are the real ones, not copies.

Also SpyGpu: a pass-through wrapper around the program's Gpu object that lets the unmodified
count_primes() run while the test copies device buffers back after chosen launches.
"""
import ctypes
import os
import numpy as np
import torch

TEST_KERNELS = r"""
// ---- test kernels (T08), appended to the unmodified program source ----
extern "C" __global__ void t_divmod(const u32 *x, const u32 *p, const u32 *inv, u32 *q, u32 *r, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { q[i] = div_inv(x[i], p[i], inv[i]); r[i] = mod_inv(x[i], p[i], inv[i]); }
}
// 2^28 consecutive x for one divisor, starting at base: thread i takes x = base + i * 4096 ... + 4095 (2^16 threads).
// Sixteen launches cover every 32-bit x; each stays far below the Windows 2-second limit.
// The reference is the device's own exact integer divide. bad[0] counts mismatches.
extern "C" __global__ void t_div_all(u32 p, u32 inv, u32 base, unsigned long long *bad)
{
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    u32 wrong = 0;
    for (u32 j = 0; j < 4096u; j++) {
        u32 x = base + i * 4096u + j;
        if (div_inv(x, p, inv) != x / p) wrong++;
        if (mod_inv(x, p, inv) != x %% p) wrong++;
    }
    if (wrong) atomicAdd(bad, (unsigned long long)wrong);
}
extern "C" __global__ void t_setup(const u64 *batch_lo, const u32 *boff, const u32 *p, const u32 *inv, const u32 *ainv,
                                   const u32 *all, u32 *ok, u32 *d0, u32 *m30, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        u32 rbk = (u32)((batch_lo[i] + p[i] - 1) %% p[i]);       // the prep kernel's expression
        u32 a = 0, b = 0;
        ok[i] = setup(batch_lo[i] + boff[i], all[i] != 0, boff[i], p[i], inv[i], ainv[i], rbk, a, b) ? 1u : 0u;
        d0[i] = a; m30[i] = b;
    }
}
"""


class UnitGpu:
    """The program's kernel source plus the test kernels, compiled the same way the program compiles."""

    def __init__(self, mod, seg_words=None):
        self.mod = mod
        self.seg_words = seg_words or mod.SEG_WORDS
        src = (mod.KERNEL + TEST_KERNELS) % {"SEG_WORDS": self.seg_words, "MAX_BATCH": mod.MAX_BATCH}
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        os.add_dll_directory(lib)
        nvrtc = ctypes.WinDLL(os.path.join(lib, "nvrtc64_120_0.dll"))
        major, minor = torch.cuda.get_device_capability()
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"unit.cu", 0, None, None) == 0
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{major}{minor}".encode())
        if nvrtc.nvrtcCompileProgram(prog, 1, opts) != 0:
            size = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode())
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size))
        cubin = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        self.cuda = ctypes.WinDLL("nvcuda.dll")
        torch.zeros(1, device="cuda")
        module = ctypes.c_void_p()
        assert self.cuda.cuModuleLoadData(ctypes.byref(module), cubin) == 0
        self.f = {}
        for name in ("t_divmod", "t_div_all", "t_setup"):
            h = ctypes.c_void_p()
            assert self.cuda.cuModuleGetFunction(ctypes.byref(h), module, name.encode()) == 0, name
            self.f[name] = h

    def launch(self, name, blocks, threads, args):
        keep = list(args)
        arr = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in keep])
        rc = self.cuda.cuLaunchKernel(self.f[name], blocks, 1, 1, threads, 1, 1, 0, None, arr, None)
        assert rc == 0, f"cuLaunchKernel {name}: {rc}"
        torch.cuda.synchronize()


def dev(a, dtype):
    """numpy array -> device tensor holding the same bytes (uint32 as int32, uint64 as int64)."""
    a = np.ascontiguousarray(a, dtype=dtype)
    return torch.from_numpy(a.view({4: np.int32, 8: np.int64}[a.itemsize])).cuda()


def host(t, dtype):
    return t.cpu().numpy().view(dtype)


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


class SpyGpu:
    """Looks like the program's Gpu to count_primes(), but calls on_launch(name, params) after each launch."""

    def __init__(self, gpu, on_launch):
        self._gpu, self._on = gpu, on_launch
        self._names = {getattr(gpu, n).value: n for n in ("sieve", "prep", "bucket_count", "bucket_scan", "bucket_scatter")}

    def __getattr__(self, name):
        return getattr(self._gpu, name)

    def launch(self, func, blocks, threads, params, shmem=0):
        name = self._names[func.value]
        self._on("before", name, blocks, threads, params)
        self._gpu.launch(func, blocks, threads, params, shmem)
        self._on("after", name, blocks, threads, params)


def read_dev(gpu, address, count, dtype):
    """Copy `count` items of `dtype` from a raw device address to a numpy array (after synchronising)."""
    torch.cuda.synchronize()
    out = np.empty(count, dtype=dtype)
    f = gpu.cuda.cuMemcpyDtoH_v2
    f.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t]
    rc = f(out.ctypes.data_as(ctypes.c_void_p), ctypes.c_ulonglong(address), out.nbytes)
    assert rc == 0, f"cuMemcpyDtoH: {rc}"
    return out
