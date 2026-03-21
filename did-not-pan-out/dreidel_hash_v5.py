"""
Dreidel Hash v5  -- 4D Dreidel Ball

The tile IS the rotation. The state IS the ball. Both operations
per round are matrix multiplies  -- pure TensorCore.

    S ← IV                        (fixed 4×4 initial matrix)
    for r in range(R):
        S ← M × S mod p           (input rotates the ball)
        S ← S × S mod p           (matrix squaring  -- ball's own momentum)
        S ← S + C[r] mod p        (round constant  -- friction)
    hash ← extract(S mod q, k)

Security basis: matrix discrete log in GL(4, GF(p)).
All arithmetic in GF(251)  -- INT8 TensorCore native.
"""

import numpy as np
from typing import List

# ── Parameters ───────────────────────────────────────────────────

FIELD = 251           # largest prime < 256, fits in INT8
ROUNDS = 8            # algebraic degree = 2^R = 256 after 8 rounds
N = 4                 # 4×4 matrices
HASH_BITS = N * N * 8 # 128

# Output extraction: use GF(q) for final projection
# With p=251 and 4×4 state, we have 16 × 8 = 128 bits directly
# No separate q needed  -- output IS the state mod 251

# ── Nothing-up-my-sleeve constants ───────────────────────────────

def _make_iv():
    """IV from first 16 primes  -- arbitrary, publicly verifiable."""
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
    return np.array(primes, dtype=np.int64).reshape(N, N)


def _make_round_constants():
    """Round constants from SHA-256 of round index.

    Nothing-up-my-sleeve: deterministic, publicly verifiable,
    no structure an attacker could exploit.
    """
    import hashlib
    constants = []
    for r in range(ROUNDS):
        h = hashlib.sha256(f"dreidel_v5_round_{r}".encode()).digest()
        rc = np.array([b % FIELD for b in h[:N * N]], dtype=np.int64).reshape(N, N)
        constants.append(rc)
    return constants


IV = _make_iv()
ROUND_CONSTANTS = _make_round_constants()

# ── Input mixing (Vandermonde) ───────────────────────────────────

def _make_mix_matrix():
    """16×16 Vandermonde mixing matrix in GF(251).
    MIX[i][j] = (i+2)^(j+1) mod 251.
    """
    nn = N * N
    mix = np.zeros((nn, nn), dtype=np.int64)
    for i in range(nn):
        base = i + 2
        val = 1
        for j in range(nn):
            val = val * base % FIELD
            mix[i, j] = val
    return mix


MIX_MATRIX = _make_mix_matrix()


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


def _to_matrix(data, p=FIELD):
    """Convert input to N×N matrix in GF(p) via Vandermonde mixing."""
    flat = _prepare_input(data)
    if not flat:
        return np.zeros((N, N), dtype=np.int64)

    nn = N * N
    cells = np.zeros(nn, dtype=np.int64)
    for i, x in enumerate(flat):
        xp = (x + 1) % p
        row = i % nn
        cells = (cells + xp * MIX_MATRIX[row]) % p

    return cells.reshape(N, N)


# ── Hash function ────────────────────────────────────────────────

def dreidel_hash_v5(data, *, p: int = FIELD, rounds: int = ROUNDS) -> int:
    """
    Dreidel Hash v5: 4D Dreidel Ball.

    Two GEMMs per round, both TensorCore native:
      1. M × S  (input rotates the ball)
      2. S × S  (ball's own angular momentum)

    Args:
        data: Input to hash.
        p:    Field prime (default 251, INT8 native).
        rounds: SPN rounds (default 8, degree 256).

    Returns:
        128-bit integer hash.
    """
    M = _to_matrix(data, p)
    S = IV.copy()

    for r in range(rounds):
        # Input rotation: M × S (GEMM #1)
        S = (M @ S) % p

        # Asymmetric injection before squaring:
        # (S + IV)² ≠ (-S + IV)² because cross terms S@IV + IV@S flip sign
        S = (S + IV) % p

        # Ball momentum: S × S (GEMM #2  -- matrix squaring, nonlinear)
        S = (S @ S) % p

        # Friction: round constant addition
        S = (S + ROUND_CONSTANTS[r]) % p

    # Extract: flatten state, pack into 128-bit integer
    flat = S.ravel()
    result = 0
    for i in range(N * N):
        result |= int(flat[i]) << (8 * i)
    return result


def dreidel_hash_v5_hex(data, **kwargs) -> str:
    h = dreidel_hash_v5(data, **kwargs)
    return format(h, "032x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v5({data!r}) = {dreidel_hash_v5_hex(data)}")
