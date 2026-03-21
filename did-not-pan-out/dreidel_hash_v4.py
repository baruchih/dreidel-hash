"""
Dreidel Hash v4  -- Matrix-native SPN construction

The tile IS the transformation matrix. Instead of flattening and
iterating, we use the tile as a matrix multiplication operand
in a Substitution-Permutation Network:

    state ← IV
    for round in range(R):
        state ← tile × state  mod p     (diffusion  -- matrix multiply)
        state ← state² mod p            (substitution  -- element-wise squaring)
        state ← state + C[round] mod p  (round constant)
    hash ← flatten(state) mod q

Everything in GF(251): INT8 TensorCore native.
4×4 state × 8 bits = 128-bit hash output.
"""

from typing import List
import numpy as np

# Single field for everything  -- fits in unsigned INT8
FIELD = 251  # largest prime < 256

# Rounds: algebraic degree = 2^R after R rounds
# 8 rounds → degree 256, well above Groebner limit
ROUNDS = 8

# Output: 4×4 = 16 elements × 8 bits = 128 bits
N = 4


def _make_iv():
    """Fixed initial state matrix  -- derived from first 16 primes mod 251."""
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
    return np.array(primes, dtype=np.int64).reshape(N, N)


def _make_round_constants():
    """Fixed round constants  -- powers of generator 6 in GF(251)."""
    g = 6  # primitive root mod 251
    constants = []
    val = 1
    for r in range(ROUNDS):
        rc = np.zeros((N, N), dtype=np.int64)
        for i in range(N):
            for j in range(N):
                val = val * g % FIELD
                rc[i, j] = val
        constants.append(rc)
    return constants


IV = _make_iv()
ROUND_CONSTANTS = _make_round_constants()


def _prepare_input(data) -> List[int]:
    if isinstance(data, (bytes, bytearray, memoryview)):
        return list(bytes(data))
    if isinstance(data, str):
        return list(data.encode("utf-8"))
    try:
        import numpy as np
        if isinstance(data, np.ndarray):
            return [int(x) & 0xFFFFFFFFFFFFFFFF for x in data.flatten()]
    except ImportError:
        pass
    if hasattr(data, "__iter__"):
        return [int(x) & 0xFFFFFFFFFFFFFFFF for x in data]
    raise TypeError(f"Cannot hash type {type(data).__name__}")


def _make_mix_matrix():
    """Precompute 16×16 Vandermonde mixing matrix in GF(251).

    MIX[i][j] = (i+2)^(j+1) mod 251.  Bases {2,3,...,17} are distinct,
    so this is an invertible Vandermonde matrix  -- each input position
    contributes to each cell with a unique multiplier.
    """
    nn = N * N
    mix = [[0] * nn for _ in range(nn)]
    for i in range(nn):
        base = i + 2
        val = 1
        for j in range(nn):
            val = val * base % FIELD
            mix[i][j] = val
    return mix


MIX_MATRIX = np.array(_make_mix_matrix(), dtype=np.int64)


def _to_matrix(data, p=FIELD):
    """Convert flat input data to an N×N matrix in GF(p).

    Uses a Vandermonde mixing matrix so each (position, cell) pair
    gets a unique multiplier.  This is intended to provide:
    - Different inputs → different matrices (within GF(p))
    - Order-sensitive (permutations produce different matrices)
    - Single-element inputs produce dense, non-diagonal matrices
    """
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


def dreidel_hash_v4(data, *, p: int = FIELD, rounds: int = ROUNDS) -> int:
    """
    Dreidel Hash v4: Matrix-native SPN construction.

    The input tile becomes the diffusion matrix in an SPN.
    All arithmetic in GF(251)  -- INT8 TensorCore native.

    Args:
        data: Input to hash (bytes, str, list, numpy array).
        p:    Field prime (default 251, fits in INT8).
        rounds: Number of SPN rounds (default 8, degree 2^8 = 256).

    Returns:
        128-bit integer hash (16 elements × 8 bits).
    """
    # Build tile matrix in GF(p)
    tile = _to_matrix(data, p)

    # Initialize state
    state = IV.copy()

    # SPN rounds  -- all numpy, no Python loops over elements
    for r in range(rounds):
        # Diffusion: matrix multiply (TensorCore GEMM on GPU)
        state = (tile @ state) % p

        # Asymmetric injection: add IV (fixed constant) before squaring
        # Breaks x/-x symmetry: (s + IV)² ≠ (-s + IV)²
        state = (state + IV) % p

        # Substitution: element-wise squaring (nonlinear)
        state = (state * state) % p

        # Round constant addition (prevents fixed points)
        state = (state + ROUND_CONSTANTS[r]) % p

    # Extract hash: flatten state, pack into integer
    flat = state.ravel()
    result = 0
    for i in range(N * N):
        result |= int(flat[i]) << (8 * i)

    return result


def dreidel_hash_v4_hex(data, **kwargs) -> str:
    h = dreidel_hash_v4(data, **kwargs)
    return format(h, "032x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v4({data!r}) = {dreidel_hash_v4_hex(data)}")
