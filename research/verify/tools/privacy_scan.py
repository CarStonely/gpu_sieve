"""Look for details of the machine that produced the results before anything is published.

Usage: python privacy_scan.py <zip file or folder> [extra word ...]
Searches every file (case-insensitive, also as UTF-16) for: the Windows user folder name, the computer
name, e-mail addresses, "Users\\<name>" style paths, and any extra words given.  Prints the files
that contain each; prints nothing but the totals when the tree is clean.  Exit code 1 if the user
name, computer name or an e-mail address is found.
"""
import os
import re
import sys
import zipfile


def entries(path):
    if os.path.isfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                yield n, z.read(n)
    else:
        for base, dirs, names in os.walk(path):
            if ".git" in dirs:
                dirs.remove(".git")
            for n in names:
                full = os.path.join(base, n)
                yield os.path.relpath(full, path).replace(os.sep, "/"), open(full, "rb").read()


def main():
    target, extra = sys.argv[1], [w.lower() for w in sys.argv[2:]]
    user = os.path.basename(os.path.expanduser("~")).lower()
    host = os.environ.get("COMPUTERNAME", "").lower()
    mail = re.compile(rb"[a-z0-9._%+-]+@[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}")
    home = re.compile(rb"users[\\/]+(?!<user>)[a-z0-9._ -]+")
    found = {"user folder name": [], "computer name": [], "e-mail address": [], "home-folder path": []}
    found.update({f"word '{w}'": [] for w in extra})
    count = 0
    for name, data in entries(target):
        count += 1
        low = data.lower()
        if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
            low = data.decode("utf-16", errors="replace").lower().encode("utf-8")
        if user and user.encode() in low:
            found["user folder name"].append(name)
        if host and host.encode() in low:
            found["computer name"].append(name)
        m = [x.group(0).decode() for x in mail.finditer(low) if not x.group(0).endswith((b".py", b".cu", b".sh", b".md"))]
        if m:
            found["e-mail address"].append(f"{name} ({', '.join(sorted(set(m))[:3])})")
        if home.search(low):
            found["home-folder path"].append(name)
        for w in extra:
            if w.encode() in low:
                found[f"word '{w}'"].append(name)
    print(f"{count} files scanned in {os.path.basename(target)}")
    for label, hits in found.items():
        print(f"  {label}: {len(hits)}" + ("" if not hits else "  -> " + "; ".join(hits[:12]) + (" ..." if len(hits) > 12 else "")))
    return 1 if found["user folder name"] or found["computer name"] or found["e-mail address"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
