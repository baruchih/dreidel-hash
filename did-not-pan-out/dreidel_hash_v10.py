"""
Dreidel Hash v10  -- Vector Oscillator with Energy Release

v3's dreidel lifted from scalar to vector. Two incommensurate fields,
charging/release mechanism, Vandermonde evaluation  -- all intact,
all operating on vectors instead of scalars.

    GF(p): big circle (2^61-1), charging happens here
    GF(q): small circle (largest prime < 2^32), release and spin here

    position, velocity = vectors of length n (one per tile column)
    Each row of the tile is one "pulse" of the accelerator.

    Charging: row-by-row vector oscillator in GF(p)
    Release:  collective energy Σ(position²) wraps around GF(q)
    Spin:     Vandermonde evaluation with vector ω₂ in GF(q)
"""

import numpy as np
from typing import List

# ── Parameters ───────────────────────────────────────────────────

DEFAULT_P = (1 << 61) - 1    # Mersenne prime, big field
DEFAULT_Q = 4294967291        # largest prime < 2^32, small field


def _prepare_input(data) -> List[int]:
    if isinstance(data, (bytes, bytearray, memoryview)):
        return list(bytes(data))
    if isinstance(data, str):
        return list(data.encode("utf-8"))
    try:
        if isinstance(data, np.ndarray):
            return [int(x) for x in data.flatten()]
    except Exception:
        pass
    if hasattr(data, "__iter__"):
        return [int(x) for x in data]
    raise TypeError(f"Cannot hash type {type(data).__name__}")


def dreidel_hash_v10(
    data,
    *,
    p: int = DEFAULT_P,
    q: int = DEFAULT_Q,
    n: int = 4,
) -> int:
    """
    Dreidel Hash v10: Vector oscillator with energy release.

    The original dreidel (v3) lifted from scalar to vector.
    Two fields, charging, release, Vandermonde  -- all preserved.

    Args:
        data: Input to hash.
        p:    Big circle prime (GF(p), default 2^61-1).
        q:    Small circle prime (GF(q), default largest < 2^32).
        n:    Tile width (default 4 for 4×4 tiles).

    Returns:
        128-bit integer hash.
    """
    flat = _prepare_input(data)
    if not flat:
        return 0

    k = n  # evaluation points = tile width

    # Reshape input into n×n tile, padding with zeros
    tile = np.zeros((n, n), dtype=object)  # object dtype for Python big ints
    for i, x in enumerate(flat[:n * n]):
        tile[i // n, i % n] = int(x)

    # ── Initialization ───────────────────────────────────────────
    position = np.array([int(tile[0, j]) % p for j in range(n)], dtype=object)
    for j in range(n):
        if position[j] == 0:
            position[j] = j + 1  # never zero

    velocity = np.ones(n, dtype=object)
    coeffs = np.zeros((k, n), dtype=object)  # k coefficient vectors of length n
    energy = 0
    released = False
    omega2 = None

    # ── Charging Phase ───────────────────────────────────────────
    for r in range(n):
        row = np.array([int(tile[r, j]) for j in range(n)], dtype=object)

        # Damped oscillator  -- vector operations
        sq = (position * position) % p
        velocity = (velocity - sq) % p
        position = (position * ((row % p) + 2) + velocity) % p

        # Coefficient accumulation in GF(q)
        force = position % q
        oq = position % q
        w = oq.copy()
        for j in range(k):
            coeffs[j] = (coeffs[j] + force * w) % q
            w = (w * oq) % q

        # Collective energy  -- sum of squares in GF(q)
        e_new = int(np.sum((position % q) * (position % q))) % q

        # Release detection  -- energy wraps around GF(q)
        if not released and r > 0 and e_new < energy:
            released = True
            omega2 = np.array([(int(position[j]) % (q - 1)) + 1
                               for j in range(n)], dtype=object)

        energy = e_new

    # Fallback release
    if not released or omega2 is None:
        omega2 = np.array([(int(position[j]) % (q - 1)) + 1
                           for j in range(n)], dtype=object)

    # ── Dreidel Phase (Vandermonde evaluation) ───────────────────
    # V[i][j] = ω₂[i]^j mod q
    # output = V × coeffs mod q
    V = np.zeros((k, k), dtype=object)
    for i in range(k):
        V[i, 0] = 1
        for j in range(1, k):
            V[i, j] = (V[i, j - 1] * int(omega2[i])) % q

    # Matrix multiply: output = V @ coeffs  (k×k @ k×n = k×n)
    output = np.zeros((k, n), dtype=object)
    for i in range(k):
        for j in range(n):
            s = 0
            for m in range(k):
                s += int(V[i, m]) * int(coeffs[m, j])
            output[i, j] = s % q

    # ── Pack output ──────────────────────────────────────────────
    flat_out = output.flatten()
    bits_per = q.bit_length()  # 32
    result = 0
    # Take first 4 elements for 128-bit output (4 × 32 = 128)
    # If more elements available, XOR-fold
    n_out = len(flat_out)
    for i in range(n_out):
        val = int(flat_out[i])
        slot = i % 4  # fold into 4 × 32-bit slots
        result ^= val << (bits_per * slot)

    # Mask to 128 bits
    result &= (1 << 128) - 1
    return result


def dreidel_hash_v10_hex(data, **kwargs) -> str:
    h = dreidel_hash_v10(data, **kwargs)
    return format(h, "032x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v10({data!r}) = {dreidel_hash_v10_hex(data)}")
