"""
Dreidel Hash v7  -- 16×16 Dreidel Ball, Dual-Prime CRT

v5 algorithm (4D ball) + v6 defense (CRT) + 16×16 TensorCore size.

    For each prime p_i in {251, 241}:
        S_i ← IV_i                    (16×16 initial state)
        for r in range(R):
            S_i ← M_i × S_i mod p_i   (GEMM #1: wmma 16×16×16 native)
            S_i ← (S_i + IV_i) mod p_i (asymmetric injection)
            S_i ← S_i × S_i mod p_i   (GEMM #2: wmma native)
            S_i ← S_i + C_i[r] mod p_i (round constant)
    hash ← xor_fold(CRT_combine(S_1, S_2)) → 128 bits

- 16×16 maps directly to wmma INT8 fragments
- Dual-prime CRT: aliasing distance 60,491
- 4 rounds (16×16 diffusion is stronger than 4×4)
- Pearl's GEMM tiles are naturally 16×16  -- zero conversion
"""

import numpy as np
import hashlib
from typing import List

# ── Parameters ───────────────────────────────────────────────────

PRIMES = [251, 241]
PRODUCT = 251 * 241           # 60491
N = 16                        # TensorCore fragment size
NN = N * N                    # 256 elements
ROUNDS = 4                    # fewer rounds  -- 16×16 diffusion is massive
HASH_BITS = 128


# ── Per-prime constants ──────────────────────────────────────────

def _make_iv(p, label):
    data = b""
    for i in range(8):
        data += hashlib.sha256(f"dreidel_v7_{label}_iv_{i}".encode()).digest()
    return np.array([b % p for b in data[:NN]], dtype=np.int64).reshape(N, N)


def _make_round_constants(p, label):
    constants = []
    for r in range(ROUNDS):
        data = b""
        for i in range(8):
            data += hashlib.sha256(f"dreidel_v7_{label}_rc_{r}_{i}".encode()).digest()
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


# ── CRT ──────────────────────────────────────────────────────────

def _extended_gcd(a, b):
    if a == 0:
        return b, 0, 1
    g, x, y = _extended_gcd(b % a, a)
    return g, y - (b // a) * x, x


_P1, _P2 = PRIMES
_, _M1, _M2 = _extended_gcd(_P1, _P2)


def _crt(r1, r2):
    return (r1 * _M2 * _P2 + r2 * _M1 * _P1) % PRODUCT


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


# ── Single-prime SPN core ───────────────────────────────────────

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


# ── Output: XOR-fold CRT-combined state to 128 bits ─────────────

def _extract_hash(s1, s2):
    """CRT combine 256 element pairs, XOR-fold to 128 bits."""
    combined = bytes(_crt(int(s1[i]), int(s2[i])) & 0xFF for i in range(NN))
    # Also fold the high byte of CRT values
    combined_hi = bytes((_crt(int(s1[i]), int(s2[i])) >> 8) & 0xFF for i in range(NN))

    result = bytearray(16)
    for i in range(NN):
        result[i % 16] ^= combined[i]
        result[(i + 7) % 16] ^= combined_hi[i]  # offset fold for mixing
    h = 0
    for i in range(16):
        h |= result[i] << (8 * i)
    return h


# ── Hash function ────────────────────────────────────────────────

def dreidel_hash_v7(data, *, rounds: int = ROUNDS) -> int:
    """
    Dreidel Hash v7: 16×16 Dreidel Ball with dual-prime CRT.

    Two GEMMs/round × 4 rounds × 2 primes = 16 GEMMs total.
    Each GEMM is a 16×16 INT8 matmul  -- maps directly to
    NVIDIA wmma::mma_sync TensorCore intrinsics.

    Returns:
        128-bit integer hash.
    """
    s1 = _hash_single_prime(data, PRIMES[0])
    s2 = _hash_single_prime(data, PRIMES[1])
    return _extract_hash(s1, s2)


def dreidel_hash_v7_hex(data, **kwargs) -> str:
    h = dreidel_hash_v7(data, **kwargs)
    return format(h, "032x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v7({data!r}) = {dreidel_hash_v7_hex(data)}")
