# CUDASieve (github.com/curtisseizert/CUDASieve) at commit 53433f46b759b5c5cc31f7979ac510203354d489,
# built with its own makefile.  The source is not edited.  The only build settings changed are the
# two the makefile's header says to change for the target GPU: GPU_ARCH and GPU_CODE (sm_86 = RTX 30 series).
# The CUDA compiler is unpacked to /opt/cuda, the makefile's default CUDA_DIR.
#
# Build context: the folder written by tools/fetch_cudasieve_inputs.py.
FROM nvidia/cuda@sha256:001469ea0f3dec85a1ca929aeea3b58ae369d4c11228b10aec1f642bb6ca7a6f

RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ make unzip xz-utils \
 && rm -rf /var/lib/apt/lists/*

COPY cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz \
     cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz \
     cuda_profiler_api-linux-x86_64-12.8.90-archive.tar.xz \
     CUDASieve-53433f46b759b5c5cc31f7979ac510203354d489.zip /dl/

RUN mkdir -p /opt/cuda \
 && for f in /dl/*.tar.xz; do tar -xJf "$f" -C /opt/cuda --strip-components=1; done \
 && ln -s lib /opt/cuda/lib64 \
 && cd /opt && unzip -q /dl/CUDASieve-53433f46b759b5c5cc31f7979ac510203354d489.zip \
 && mv CUDASieve-53433f46b759b5c5cc31f7979ac510203354d489 cudasieve

ENV LD_LIBRARY_PATH=/opt/cuda/lib
WORKDIR /opt/cudasieve

# "make obj/" first: the makefile's rule for obj/main.o does not list the obj/ folder as a prerequisite,
# so a plain "make" on a fresh checkout fails with "can't create obj/main.o".  obj/ is the makefile's own target.
RUN (g++ --version | head -n 1; /opt/cuda/bin/nvcc --version | tail -n 2) > build.log \
 && make obj/ >> build.log 2>&1 \
 && make GPU_ARCH=compute_86 GPU_CODE=sm_86 >> build.log 2>&1; code=$?; cat build.log; exit $code
