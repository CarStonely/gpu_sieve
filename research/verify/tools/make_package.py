"""T15: build the reproduction package for the frozen release.

Usage: python make_package.py
Writes <root>/release/gpu_sieve5_verification_<revision>.zip with the program, the test and benchmark
scripts, the documents, all raw results and logs, and a manifest of SHA-256 hashes. The one large file,
results/raw_results.csv, goes in compressed as raw_results.csv.xz, with a note giving its size, row
count and SHA-256 when unpacked. Third-party programs
(primecount, primesieve, compute-sanitizer, PyTorch, CUDASieve and its build inputs) are not included; REPRODUCIBILITY.md says which
versions to get. In the copies of text files that go into the package, this machine's folder names are
replaced by <root>, <scratch> and <user>; gpu_sieve5.py itself is copied byte for byte.
"""
import hashlib
import lzma
import os
import re
import zipfile

import vlib

TEXT = (".txt", ".log", ".csv", ".md", ".json", ".diff", ".py", ".sh", ".tex", ".cff")
WORK_KEEP = ("README.txt", "stage1_gpu_sieve5.py", "ab_new_0560938e.py", "before_release_patch.py")
RAW_ARC = "research/verify/results/raw_results.csv"
RAW_NOTE = """raw_results.csv.xz holds one row for every comparison the tests logged, for all revisions.

Unpacked: {size:,} bytes, {rows:,} rows after the header line.
SHA-256 of the unpacked file: {sha}

To unpack it:   python -c "import lzma, shutil; shutil.copyfileobj(lzma.open('raw_results.csv.xz'), open('raw_results_unpacked.csv', 'wb'))"
(xz -dk and 7-Zip also open it.) To read it without unpacking, see raw_rows() in tools/vlib.py.

Tests that are run again append their rows to a new file, raw_results.csv, next to the archive.
tools/make_summary.py reads both.
"""
README = """Verification package for gpu_sieve5.py, release {rev}

gpu_sieve5.py counts the primes below N (0 <= N <= 10^15) on an NVIDIA GPU.

Start here:
  paper/gpu_sieve5_report.pdf                the technical report: design, measurements, verification
  CHANGELOG.md                               what changed in this release
  research/verify/docs/REPRODUCIBILITY.md    how to rerun every test and benchmark
  research/verify/docs/SUPPORTED_RANGE.md    what input and settings are accepted
  research/verify/docs/CORRECTNESS_PROOF.md  the correctness argument, mapped to source lines
  research/verify/results/TEST_SUMMARY.md    outcome of every test on this release
  research/verify/results/benchmark_summary.md, competitors.md, hardware.json

SHA-256 of gpu_sieve5.py: {sha}
MANIFEST.txt lists the SHA-256 of every file in this package.

Status: the results in this package were produced on one PC by the author's tooling. They have not
been reproduced independently. Licence: MIT, see LICENSE.
In the logs, folder names of the original machine are replaced by <root>, <scratch> and <user>,
and the name of one unrelated desktop program in a list of GPU users by <desktop app>.
"""


def main():
    root, rev = vlib.ROOT, vlib.revision()
    sha = hashlib.sha256(open(vlib.SIEVE, "rb").read()).hexdigest()
    files = [("gpu_sieve5.py", vlib.SIEVE), ("research/phase3/tools/cubin_cmp.py", os.path.join(root, "research", "phase3", "tools", "cubin_cmp.py"))]
    for name in ("LICENSE", "CHANGELOG.md", "CITATION.cff"):
        if os.path.exists(os.path.join(root, name)):
            files.append((name, os.path.join(root, name)))
    paper = os.path.join(root, "paper")
    for name in sorted(os.listdir(paper)) if os.path.isdir(paper) else ():
        if name.endswith((".tex", ".pdf")):     # the report's source and, if it has been compiled, the PDF
            files.append(("paper/" + name, os.path.join(paper, name)))
    for base, _, names in os.walk(vlib.VERIFY):
        if "__pycache__" in base:
            continue
        if os.path.basename(base) == "work":    # working folder: only the copies that result files refer to
            names = [n for n in names if n in WORK_KEEP]
        for name in sorted(names):
            if name in ("raw_results.csv.xz", "raw_results_archive.txt") and os.path.basename(base) == "results":
                continue    # written below from the rows themselves
            full = os.path.join(base, name)
            files.append((os.path.relpath(full, root).replace("\\", "/"), full))
    user = os.path.basename(os.path.expanduser("~"))
    swaps = []
    for path, label in ((root, "<root>"), (os.environ.get("SCRATCH_DIR", ""), "<scratch>"), (os.path.expanduser("~"), "<user-home>")):
        if path:
            for variant in {path, path.replace("\\", "/"), path.replace("\\", "\\\\"), "/" + path[0].lower() + path[2:].replace("\\", "/")}:
                swaps.append((variant, label))
    swaps.sort(key=lambda s: -len(s[0]))
    out_dir = os.path.join(root, "release")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"gpu_sieve5_verification_{rev}.zip")
    manifest, scrubbed = [], 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, full in files:
            data = open(full, "rb").read()
            if arc == RAW_ARC and os.path.exists(full + ".xz"):
                # A copy that already has the archive: its rows come first, then the rows logged since.
                data = lzma.decompress(open(full + ".xz", "rb").read()) + data.split(b"\n", 1)[1]
            if arc != "gpu_sieve5.py" and arc.endswith(TEXT):
                text = data.decode("utf-8", errors="replace")
                before = text
                for a, b in swaps:
                    text = re.sub(re.escape(a), lambda m: b, text, flags=re.IGNORECASE)
                text = re.sub(r"(?i)(users[\\/]+)" + re.escape(user), lambda m: m.group(1) + "<user>", text)
                # A path that a log line cut off part-way matches none of the full names above.
                text = re.sub(r"(?i)(?:[a-z]:[\\/]+users[\\/]+<user>|<user-home>)[\\/]+appdata[\\/]+[^\s'\",\]]*", lambda m: "<path cut off in the log>", text)
                # In a list of the programs that were using the GPU, one unrelated desktop program is not named.
                text = re.sub(r"(?im)^(\s*[\d.]+\s+\S+\s+\d+\s+)" + "cl" + "aude" + r"\b", lambda m: m.group(1) + "<desktop app>", text)
                scrubbed += text != before
                data = text.encode("utf-8")
            if arc == RAW_ARC:
                note = RAW_NOTE.format(size=len(data), rows=data.count(b"\n") - 1, sha=hashlib.sha256(data).hexdigest()).encode("utf-8")
                z.writestr(arc[:-4] + "_archive.txt", note)
                manifest.append(f"{hashlib.sha256(note).hexdigest()}  {arc[:-4]}_archive.txt")
                arc, data = arc + ".xz", lzma.compress(data, preset=6)
            z.writestr(arc, data)
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {arc}")
        z.writestr("README.txt", README.format(rev=rev, sha=sha))
        z.writestr("MANIFEST.txt", "\n".join(manifest) + "\n")
    print(f"wrote release/{os.path.basename(out)}: {len(manifest)} files, {os.path.getsize(out) / 2**20:.1f} MB, {scrubbed} files had folder names replaced")
    # Self-check: the program inside the package is byte-identical, and no home folder name is left in text files.
    with zipfile.ZipFile(out) as z:
        assert hashlib.sha256(z.read("gpu_sieve5.py")).hexdigest() == sha
        left = [n for n in z.namelist() if n.endswith(TEXT) and n != "gpu_sieve5.py" and user.lower().encode() in z.read(n).lower()]
    print("files still containing the user folder name:", left or "none")


main()
