"""Rewrite log files that Windows PowerShell saved as UTF-16 into UTF-8 (LF line ends), in place.

Usage: python to_utf8.py <file> [<file> ...]
Files that are already UTF-8 are left alone.  Needed so make_package.py can replace folder names in them.
"""
import sys

for path in sys.argv[1:]:
    data = open(path, "rb").read()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16").replace("\r\n", "\n")
        open(path, "w", encoding="utf-8", newline="\n").write(text)
        print("converted", path)
    else:
        print("already utf-8", path)
