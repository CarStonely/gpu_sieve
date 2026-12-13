"""Assemble the folder that goes on GitHub from the verification package.

Usage: python make_repo.py <new empty folder>
       python make_repo.py <existing repository folder> --update     (for a later release)

The package (release/gpu_sieve5_verification_<revision>.zip) already has the program, scripts, documents
and results with the original machine's folder names replaced.  This script unpacks it and adds the
repository's own files: README.md, requirements.txt, .gitignore, .gitattributes.  The package's
README.txt is left out (README.md replaces it).  Third-party programs are never copied.

Afterwards it checks that gpu_sieve5.py is byte-identical to the tested release and that every file
listed in MANIFEST.txt has the listed SHA-256.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile

import vlib


def clear_work_tree(dest):
    """Empty an existing repository folder (everything except .git) for a new release.

    Only a folder this script made before (it has .git and MANIFEST.txt) and whose files are all
    committed is touched, so nothing can be lost: the previous state stays in the git history.
    """
    if not (os.path.isdir(os.path.join(dest, ".git")) and os.path.isfile(os.path.join(dest, "MANIFEST.txt"))):
        raise SystemExit(f"{dest} is not a repository made by this script")
    status = subprocess.run(["git", "-C", dest, "status", "--porcelain"], capture_output=True, text=True, check=True)
    if status.stdout.strip():
        raise SystemExit(f"{dest} has uncommitted changes; commit or discard them first")
    for name in os.listdir(dest):
        if name == ".git":
            continue
        path = os.path.join(dest, name)
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)


def main():
    dest = os.path.abspath(sys.argv[1])
    if sys.argv[2:] == ["--update"]:
        clear_work_tree(dest)
    elif os.path.exists(dest) and os.listdir(dest):
        raise SystemExit(f"{dest} is not empty")
    os.makedirs(dest, exist_ok=True)
    rev = vlib.revision()
    with zipfile.ZipFile(os.path.join(vlib.ROOT, "release", f"gpu_sieve5_verification_{rev}.zip")) as z:
        for name in z.namelist():
            if name == "README.txt":
                continue
            target = os.path.join(dest, *name.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(z.read(name))
    here = os.path.dirname(os.path.abspath(__file__))
    for src, name in ((os.path.join(vlib.ROOT, "README.md"), "README.md"), (os.path.join(vlib.ROOT, "requirements.txt"), "requirements.txt"),
                      (os.path.join(here, "repo_gitignore.txt"), ".gitignore"), (os.path.join(here, "repo_gitattributes.txt"), ".gitattributes")):
        shutil.copyfile(src, os.path.join(dest, name))

    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()   # noqa: E731
    same = sha(os.path.join(dest, "gpu_sieve5.py")) == sha(vlib.SIEVE)
    bad = 0
    lines = open(os.path.join(dest, "MANIFEST.txt"), encoding="utf-8").read().splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        bad += sha(os.path.join(dest, *name.split("/"))) != digest
    count = sum(len(names) for _, _, names in os.walk(dest))
    size = sum(os.path.getsize(os.path.join(b, n)) for b, _, names in os.walk(dest) for n in names)
    print(f"{count} files, {size / 2**20:.1f} MB in {os.path.basename(dest)}")
    print(f"gpu_sieve5.py identical to the tested release ({rev}): {same}")
    print(f"MANIFEST.txt: {len(lines)} files listed, {bad} with a different hash")
    return 0 if same and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
