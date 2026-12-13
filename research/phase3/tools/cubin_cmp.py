# Compile the kernel source of two builds with NVRTC and report whether the machine code is identical.
# Usage: python cubin_cmp.py <a.py> <b.py>
import ctypes, hashlib, importlib.util, os, sys
import torch

def cubin(path):
    spec = importlib.util.spec_from_file_location("m" + hashlib.md5(path.encode()).hexdigest(), path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    src = m.KERNEL % {"SEG_WORDS": m.SEG_WORDS, "MAX_BATCH": m.MAX_BATCH}
    lib = os.path.join(os.path.dirname(torch.__file__), "lib"); os.add_dll_directory(lib)
    nvrtc = ctypes.WinDLL(os.path.join(lib, "nvrtc64_120_0.dll"))
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"sieve4.cu", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=sm_86")
    assert nvrtc.nvrtcCompileProgram(prog, 1, opts) == 0
    size = ctypes.c_size_t(); assert nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size)) == 0
    buf = ctypes.create_string_buffer(size.value); assert nvrtc.nvrtcGetCUBIN(prog, buf) == 0
    return buf.raw

a, b = cubin(sys.argv[1]), cubin(sys.argv[2])
print(sys.argv[1], len(a), "bytes", hashlib.sha256(a).hexdigest()[:16])
print(sys.argv[2], len(b), "bytes", hashlib.sha256(b).hexdigest()[:16])
print("identical machine code" if a == b else f"DIFFERENT: {sum(x != y for x, y in zip(a, b))} differing bytes of {min(len(a), len(b))}")
