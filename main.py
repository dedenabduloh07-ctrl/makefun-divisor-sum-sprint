# SPDX-License-Identifier: MIT
"""Sum of divisors for up to 128 integers below 2^62, fast.

sigma(n) is multiplicative, so the work is factoring: strip small
primes with one gcd against their primorial, prove the cofactor
prime or composite with a Miller-Rabin base set that is exact below
2^64, take perfect squares apart by their root, and split the rest
with Brent's Pollard rho (batched gcds, deterministic constants).
Prime powers then contribute (p^(e+1) - 1) / (p - 1) each.
Standard library only; identical inputs are answered from a cache.
"""
import os
import sys
from math import gcd, isqrt


def _sieve(limit):
    flags = bytearray(b"\x01") * (limit + 1)
    flags[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if flags[i]:
            step = flags[i * i::i]
            flags[i * i::i] = b"\x00" * len(step)
    return [i for i in range(limit + 1) if flags[i]]


_SMALL = _sieve(1000)
_PRIMORIAL = 1
for _p in _SMALL:
    _PRIMORIAL *= _p

_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _BASES:
        a %= n
        if not a:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n):
    if n % 2 == 0:
        return 2
    # Local binding: the batched-gcd loop below calls gcd often, and
    # a global lookup per call is measurable on hard semiprimes.
    _gcd = gcd
    c = 1
    while True:
        y, r, q, g = 2, 1, 1, 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(64, r - k)):
                    y = (y * y + c) % n
                    if x != y:
                        q = q * (x - y) % n
                g = _gcd(q, n)
                k += 64
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = _gcd(abs(x - ys), n)
        if g != n:
            return g
        c += 1


def collect(n, counts):
    if n == 1:
        return
    if prime(n):
        counts[n] = counts.get(n, 0) + 1
        return
    root = isqrt(n)
    if root * root == n:
        collect(root, counts)
        collect(root, counts)
        return
    d = rho(n)
    collect(d, counts)
    collect(n // d, counts)


def sigma(n, cache):
    if n in cache:
        return cache[n]
    original = n
    counts = {}
    if gcd(n, _PRIMORIAL) > 1:
        for p in _SMALL:
            if p * p > n:
                break
            while n % p == 0:
                counts[p] = counts.get(p, 0) + 1
                n //= p
            if n == 1:
                break
    if n > 1:
        collect(n, counts)
    total = 1
    for p, e in counts.items():
        total *= (pow(p, e + 1) - 1) // (p - 1)
    cache[original] = total
    return total


def solve(text):
    nums = [int(tok) for tok in text.split()]
    if not nums:
        return ""
    values = nums[1:1 + nums[0]]
    cache = {}
    return "\n".join(str(sigma(v, cache)) for v in values) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                answer = solve(fh.read())
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(answer)
    else:
        sys.stdout.write(solve(sys.stdin.read()))


if __name__ == "__main__":
    main()
