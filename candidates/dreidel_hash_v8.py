"""
Dreidel Hash v8  -- 16×16 Dreidel Ball, 4-Prime CRT

Same 4D ball algorithm, scaled to 4 primes for ~32-bit effective field.
Aliasing distance: 3,365,952,247 (~3.4 billion).

    For each prime p_i in {251, 241, 239, 233}:
        S_i ← IV_i
        for r in range(4):
            S_i ← M_i × S_i mod p_i     (GEMM #1)
            S_i ← (S_i + IV_i) mod p_i   (asymmetric injection)
            S_i ← S_i × S_i mod p_i      (GEMM #2)
            S_i ← S_i + C_i[r] mod p_i   (round constant)
    hash ← xor_fold(CRT_combine(S_1, S_2, S_3, S_4)) → 128 bits

4 rounds × 2 GEMMs × 4 primes = 32 TensorCore matmuls per hash.
Each matmul is 16×16 INT8  -- designed for wmma on A100 (not yet benchmarked on TC hardware).
"""

import numpy as np
import hashlib
from typing import List
from functools import reduce

# ── Parameters ───────────────────────────────────────────────────

PRIMES = [251, 241, 239, 233]
PRODUCT = reduce(lambda a, b: a * b, PRIMES)  # 3,365,952,247
N = 16
NN = N * N
ROUNDS = 4
HASH_BITS = 128


# ── CRT for multiple primes ─────────────────────────────────────

def _extended_gcd(a, b):
    if a == 0:
        return b, 0, 1
    g, x, y = _extended_gcd(b % a, a)
    return g, y - (b // a) * x, x


def _precompute_crt():
    """Precompute CRT coefficients for multi-prime reconstruction."""
    # For primes p1, p2, ..., pk:
    # x = Σ_i (r_i * N_i * M_i) mod PRODUCT
    # where N_i = PRODUCT / p_i, and M_i = N_i^(-1) mod p_i
    coeffs = []
    for i, p in enumerate(PRIMES):
        ni = PRODUCT // p
        _, mi, _ = _extended_gcd(ni % p, p)
        mi = mi % p
        coeffs.append((ni * mi) % PRODUCT)
    return coeffs


CRT_COEFFS = _precompute_crt()


def _crt_combine(residues):
    """Combine residues from multiple primes via CRT."""
    result = 0
    for r, c in zip(residues, CRT_COEFFS):
        result = (result + r * c) % PRODUCT
    return result


# ── Per-prime constants ──────────────────────────────────────────

def _make_iv(p, label):
    data = b""
    for i in range(8):
        data += hashlib.sha256(f"dreidel_v8_{label}_iv_{i}".encode()).digest()
    return np.array([b % p for b in data[:NN]], dtype=np.int64).reshape(N, N)


def _make_round_constants(p, label):
    constants = []
    for r in range(ROUNDS):
        data = b""
        for i in range(8):
            data += hashlib.sha256(f"dreidel_v8_{label}_rc_{r}_{i}".encode()).digest()
        rc = np.array([b % p for b in data[:NN]], dtype=np.int64).reshape(N, N)
        constants.append(rc)
    return constants


def _make_mix_matrix(p):
    mix = np.zeros((NN, NN), dtype=np.int64)
    for i in range(NN):
        base = (i + 2) % p
        if base == 0:
            base = 1
        val = 1
        for j in range(NN):
            val = val * base % p
            mix[i, j] = val
    return mix


PRIME_DATA = {}
for _p in PRIMES:
    _label = f"p{_p}"
    PRIME_DATA[_p] = {
        'iv': _make_iv(_p, _label),
        'rc': _make_round_constants(_p, _label),
        'mix': _make_mix_matrix(_p),
    }


# ── Input handling ───────────────────────────────────────────────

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


# ── Single-prime SPN core ────────────────────────────────────────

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


# ── Output: CRT combine + XOR fold ──────────────────────────────

def _extract_hash(states):
    """CRT combine 256 element tuples from 4 primes, XOR-fold to 128 bits."""
    result = bytearray(16)
    for i in range(NN):
        residues = [int(s[i]) for s in states]
        combined = _crt_combine(residues)
        # Fold all 4 bytes of the combined value
        for byte_idx in range(4):
            b = (combined >> (8 * byte_idx)) & 0xFF
            result[(i + byte_idx * 3) % 16] ^= b
    h = 0
    for i in range(16):
        h |= result[i] << (8 * i)
    return h


# ── Hash function ────────────────────────────────────────────────

def dreidel_hash_v8(data, *, rounds: int = ROUNDS) -> int:
    """
    Dreidel Hash v8: 16×16 Dreidel Ball with 4-prime CRT.

    4 rounds × 2 GEMMs × 4 primes = 32 TensorCore matmuls.
    Effective field: ~3.4 billion (aliasing distance).
    Each GEMM is 16×16 INT8  -- wmma native on A100.

    Returns:
        128-bit integer hash.
    """
    states = [_hash_single_prime(data, p) for p in PRIMES]
    return _extract_hash(states)


def dreidel_hash_v8_hex(data, **kwargs) -> str:
    h = dreidel_hash_v8(data, **kwargs)
    return format(h, "032x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v8({data!r}) = {dreidel_hash_v8_hex(data)}")
