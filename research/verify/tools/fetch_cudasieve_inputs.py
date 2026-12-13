"""Download the approved inputs for the CUDASieve build and check their SHA-256.

Approved by the user on 2026-12-07 ("Lean Docker set"):
  NVIDIA CUDA 12.8.1 redistributable archives (linux-x86_64): cuda_nvcc, cuda_cudart, cuda_profiler_api
  CUDASieve source at commit 53433f46b759b5c5cc31f7979ac510203354d489

Usage: python fetch_cudasieve_inputs.py <destination folder>
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

NV = "https://developer.download.nvidia.com/compute/cuda/redist/"
COMMIT = "53433f46b759b5c5cc31f7979ac510203354d489"
# name, url, expected size (None = not published), expected sha256 (None = not published)
ITEMS = [
    ("cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz",
     NV + "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz",
     79015464, "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"),
    ("cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz",
     NV + "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz",
     1354240, "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68"),
    ("cuda_profiler_api-linux-x86_64-12.8.90-archive.tar.xz",
     NV + "cuda_profiler_api/linux-x86_64/cuda_profiler_api-linux-x86_64-12.8.90-archive.tar.xz",
     16180, "f97b3779e909caa5edf56606432ec1dd3173a5d3d503ef39f367467dbdb006b7"),
    (f"CUDASieve-{COMMIT}.zip",
     f"https://github.com/curtisseizert/CUDASieve/archive/{COMMIT}.zip", None, None),
]


def main():
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    ok = True
    lines = []
    for name, url, size, sha in ITEMS:
        target = dest / name
        if not target.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as r, open(target, "wb") as f:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
        data = target.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        good = (size is None or len(data) == size) and (sha is None or got == sha)
        ok &= good
        note = "matches NVIDIA's published hash" if sha else "no published hash (pinned by commit)"
        lines.append(f"{'OK ' if good else 'BAD'} {name}  {len(data)} bytes  sha256={got}  {note}")
    text = "\n".join(lines)
    print(text)
    (dest / "DOWNLOADS.txt").write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
