# Apply the exact-input fix (plan item T09) to gpu_sieve5.py. Host-side only: the GPU kernels are untouched.
# Usage: python input_fix.py <in.py> <out.py>
import sys

s = open(sys.argv[1], encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, "expected exactly one match for: " + old[:60]
    s = s.replace(old, new)


rep("import argparse\nimport ctypes\nimport heapq\nimport math\nimport os\nimport time\n",
    "import argparse\nimport ctypes\nimport decimal\nimport heapq\nimport math\nimport operator\nimport os\nimport re\nimport time\n")

rep(r'''# Size of one chunk in 32-bit words.''', r'''# Largest bound accepted. Counts have been checked against independent programs
# up to here; the 32-bit offsets inside a batch would allow about 3 * 10^15
# with the default settings, but nothing above this limit has been tested.
MAX_N = 10**15

# Size of one chunk in 32-bit words.''')

rep(r'''    Returns:
        The number of primes below n. Every setting gives the same answer;
        they only change the speed.
    """
    if n <= 2:
        return 0
''', r'''    Returns:
        The number of primes below n. Every setting gives the same answer;
        they only change the speed.

    Raises:
        TypeError: n is not an integer (a float is refused, not rounded).
        ValueError: n is negative or above MAX_N.
    """
    n = operator.index(n)
    if n < 0 or n > MAX_N:
        raise ValueError(f"n must be between 0 and {MAX_N}, got {n}")
    if n <= 2:
        return 0
''')

rep(r'''def main():
    """Command-line entry point: parse the arguments, count, print the result and the time."""
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=float, default=1e9, help="count primes below N (1e12 is fine)")
''', r'''def parse_limit(text):
    """Turn the bound given on the command line into an exact integer.

    Accepts plain digits (1000000) and scientific notation that names a whole
    number (1e6, 2.5e9). The value is never passed through a float, so every
    digit of a long bound counts. Anything else is refused: negative numbers,
    fractions, text, and bounds above MAX_N.
    """
    if not re.fullmatch(r"\+?[0-9]+(\.[0-9]+)?([eE]\+?[0-9]+)?", text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number; write it like 1000000 or 1e6")
    try:
        d = decimal.Decimal(text)
    except decimal.InvalidOperation:
        raise argparse.ArgumentTypeError(f"{text!r} is out of range") from None
    if d > MAX_N:
        raise argparse.ArgumentTypeError(f"N must be at most {MAX_N}")
    if d != d.to_integral_value():
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number")
    return int(d)


def main():
    """Command-line entry point: parse the arguments, count, print the result and the time."""
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=parse_limit, default=10**9,
                    help="count primes below N; N itself is not counted (digits or 1e12 style, at most 10^15)")
''')
rep("    a = ap.parse_args()\n    n = int(a.n)\n", "    a = ap.parse_args()\n    n = a.n\n")
open(sys.argv[2], "w", encoding="utf-8", newline="").write(s)
print("wrote", sys.argv[2])
