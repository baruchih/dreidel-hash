"""
Dreidel Hash v6  -- 4D Dreidel Ball with CRT (dual-prime)

Same matrix-native SPN as v5, but runs two parallel instances
with different primes (251, 241) and combines via CRT.

    For each prime p_i:
        S_i ← IV_i
        for r in range(R):
            S_i ← M_i × S_i mod p_i
            S_i ← (S_i + IV_i) mod p_i
            S_i ← S_i × S_i mod p_i
            S_i ← S_i + C_i[r] mod p_i
    hash ← CRT_combine(S_1, S_2)

Effective field: 251 × 241 = 60,491 per element (~16 bits).
Aliasing distance: 60,491 (vs 251 in v5).
16 elements × 16 bits = 256 bits of state → truncate to 128.
Cost: 2× the GEMMs of v5 (all still INT8 TensorCore native).
"""

import numpy as np
import hashlib
from typing import List

# ── Parameters ───────────────────────────────────────────────────

PRIMES = [251, 241]           # two primes, both fit in INT8
PRODUCT = 251 * 241           # 60491  -- effective field per element
ROUNDS = 8
N = 4
NN = N * N
HASH_BITS = 128               # truncate combined output to 128 bits


# ── Per-prime constants ──────────────────────────────────────────

def _make_iv(p):
    primes16 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
    return np.array([x % p for x in primes16], dtype=np.int64).reshape(N, N)


def _make_round_constants(p, label):
    constants = []
    for r in range(ROUNDS):
        h = hashlib.sha256(f"dreidel_v6_{label}_round_{r}".encode()).digest()
        rc = np.array([b % p for b in h[:NN]], dtype=np.int64).reshape(N, N)
        constants.append(rc)
    return constants


def _make_mix_matrix(p):
    mix = np.zeros((NN, NN), dtype=np.int64)
    for i in range(NN):
        base = i + 2
        val = 1
        for j in range(NN):
            val = val * base % p
            mix[i, j] = val
    return mix


# Build constants for each prime
PRIME_DATA = {}
for p in PRIMES:
    label = f"p{p}"
    PRIME_DATA[p] = {
        'iv': _make_iv(p),
        'rc': _make_round_constants(p, label),
        'mix': _make_mix_matrix(p),
    }


# ── CRT combination ─────────────────────────────────────────────

def _extended_gcd(a, b):
    if a == 0:
        return b, 0, 1
    g, x, y = _extended_gcd(b % a, a)
    return g, y - (b // a) * x, x


def _crt_combine(r1, r2, p1, p2):
    """Chinese Remainder Theorem: find x such that x≡r1 (mod p1), x≡r2 (mod p2)."""
    _, m1, m2 = _extended_gcd(p1, p2)
    return (r1 * m2 * p2 + r2 * m1 * p1) % (p1 * p2)


# ── Input conversion ────────────────────────────────────────────

def _prepare_input(data) -> List[int]:
    if isinstance(data, (bytes, bytearray, memoryview)):
        return list(bytes(data))
    if isinstance(data, str):
        return list(data.encode("utf-8"))
    try:
        if isinstance(data, np.ndarray):
            return [int(x) & 0xFFFFFFFFFFFFFFFF for x in data.flatten()]
    except Exception:
        pass
    if hasattr(data, "__iter__"):
        return [int(x) & 0xFFFFFFFFFFFFFFFF for x in data]
    raise TypeError(f"Cannot hash type {type(data).__name__}")


def _to_matrix(data, p, mix):
    flat = _prepare_input(data)
    if not flat:
        return np.zeros((N, N), dtype=np.int64)
    cells = np.zeros(NN, dtype=np.int64)
    for i, x in enumerate(flat):
        xp = (x + 1) % p
        row = i % NN
        cells = (cells + xp * mix[row]) % p
    return cells.reshape(N, N)


# ── Single-prime hash (v5 core) ─────────────────────────────────

def _hash_single_prime(data, p):
    pd = PRIME_DATA[p]
    M = _to_matrix(data, p, pd['mix'])
    S = pd['iv'].copy()
    iv = pd['iv']

    for r in range(ROUNDS):
        S = (M @ S) % p
        S = (S + iv) % p
        S = (S @ S) % p
        S = (S + pd['rc'][r]) % p

    return S.ravel()


# ── Hash function ────────────────────────────────────────────────

def dreidel_hash_v6(data, *, rounds: int = ROUNDS) -> int:
    """
    Dreidel Hash v6: dual-prime 4D Dreidel Ball.

    Runs v5 core with two primes (251, 241) in parallel,
    combines via CRT for 60,491 effective field per element.

    Returns:
        128-bit integer hash.
    """
    p1, p2 = PRIMES

    # Run two parallel v5 instances
    s1 = _hash_single_prime(data, p1)
    s2 = _hash_single_prime(data, p2)

    # CRT combine: each element becomes value in [0, p1*p2)
    combined = [_crt_combine(int(s1[i]), int(s2[i]), p1, p2)
                for i in range(NN)]

    # Pack into integer  -- each combined element is ~16 bits
    # Take enough bits for 128-bit output
    bits_per = PRODUCT.bit_length()  # 16 bits
    result = 0
    for i in range(NN):
        result |= (combined[i] & 0xFFFF) << (16 * i)

    # Truncate to 128 bits
    result &= (1 << HASH_BITS) - 1
    return result


def dreidel_hash_v6_hex(data, **kwargs) -> str:
    h = dreidel_hash_v6(data, **kwargs)
    return format(h, "032x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v6({data!r}) = {dreidel_hash_v6_hex(data)}")
