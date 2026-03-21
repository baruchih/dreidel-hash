"""
Dreidel Hash v11  -- Quantum Wavefunction with State-Coupled Circulant Hamiltonian

v3's dreidel lifted from scalar to quantum wavefunction. Each row of
the tile constructs a circulant Hamiltonian that evolves the state via
matrix-vector multiply -- cross-column coupling at every step.

The circulant rotation offset is derived from the current wavefunction
state in GF(q), coupling the two fields throughout the charging phase.
Physically: the magnetic field in the accelerator rotates the beam's
phase as it passes through each section. The rotation angle depends on
the beam's current energy.

    GF(p): big circle (2^61-1) -- wavefunction (charging) lives here
    GF(q): small circle (largest prime < 2^32) -- measurement (output) lives here

    Per row: offset = position[0] mod q mod n
             H = circulant(row, offset)
             position = H @ position + velocity
    Release: when collective energy Σ(position²) wraps around GF(q)
    Output:  Vandermonde evaluation with vector ω₂ in GF(q)

    Total: n+1 GEMMs per hash (n circulant matmuls + 1 Vandermonde)
"""

import numpy as np
from typing import List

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


def _circulant(row, p, offset=0):
    """Build n×n circulant matrix from row vector in GF(p).

    H[i][j] = row[(j - i + offset) % n]

    The offset rotates the circulant structure based on current state.
    Physically: the magnetic field's phase angle depends on the beam's
    current energy. Different beam state → different field rotation →
    different coupling between particles.

    Without offset (v11 original): fixed spectral structure, DFT-diagonalizable.
    With state-dependent offset: spectral structure varies per step,
    breaking precomputation of eigenvalues.

    Every element of the output depends on every element of the input row.
    """
    n = len(row)
    H = np.zeros((n, n), dtype=object)
    for i in range(n):
        for j in range(n):
            H[i, j] = int(row[(j - i + offset) % n]) % p
    return H


def dreidel_hash_v11(
    data,
    *,
    p: int = DEFAULT_P,
    q: int = DEFAULT_Q,
    n: int = 4,
) -> int:
    """
    Dreidel Hash v11: Quantum wavefunction with circulant Hamiltonian.

    Each row of the tile becomes a circulant matrix that evolves the
    wavefunction via GEMM. Full cross-column coupling at every step.

    Args:
        data: Input to hash.
        p:    Big circle prime (GF(p)).
        q:    Small circle prime (GF(q)).
        n:    Tile width.

    Returns:
        128-bit integer hash.
    """
    flat = _prepare_input(data)
    if not flat:
        return 0

    if len(flat) > n * n:
        raise ValueError(
            f"Input has {len(flat)} elements but tile size is {n}x{n} ({n*n} max). "
            f"v11 hashes fixed-size tiles, not arbitrary-length data."
        )

    k = n

    # Build tile (pad with zeros if shorter than n*n)
    tile = np.zeros((n, n), dtype=object)
    for i, x in enumerate(flat):
        tile[i // n, i % n] = int(x)

    # ── Initialization ───────────────────────────────────────────
    # IV = accelerator geometry  -- fixed, asymmetric starting positions.
    # The first input pulse (tile row 0) shifts particles from these
    # positions. Constant tiles shift uniformly, but the IV ensures
    # particles start at different positions  -- like a real accelerator.
    _iv_primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
    position = np.array([(_iv_primes[j % len(_iv_primes)] + int(tile[0, j])) % p
                         for j in range(n)], dtype=object)

    velocity = np.ones(n, dtype=object)
    coeffs = np.zeros((k, n), dtype=object)
    energy = 0
    released = False
    omega2 = None

    # ── Charging Phase (Hamiltonian evolution) ────────────────────
    for r in range(n):
        row = np.array([int(tile[r, j]) for j in range(n)], dtype=object)

        # State-dependent rotation offset  -- couples GF(p) and GF(q)
        # throughout the charging phase.
        # Physically: the magnetic field's phase angle depends on the
        # beam's current energy. The beam shapes the field that shapes
        # the beam  -- genuine field-particle coupling.
        offset = int(position[0]) % q % n

        # Build circulant Hamiltonian from input row with state-dependent rotation
        H = _circulant(row, p, offset)

        # Damped oscillator
        sq = (position * position) % p
        velocity = (velocity - sq) % p

        # Hamiltonian evolution: position = H @ position + velocity
        # This GEMM provides full cross-column coupling (entanglement)
        new_pos = np.zeros(n, dtype=object)
        for i in range(n):
            s = 0
            for j in range(n):
                s += int(H[i, j]) * int(position[j])
            new_pos[i] = (s + int(velocity[i])) % p
        position = new_pos

        # Coefficient accumulation in GF(q)
        force = np.array([int(position[j]) % q for j in range(n)], dtype=object)
        oq = np.array([int(position[j]) % q for j in range(n)], dtype=object)
        w = oq.copy()
        for j in range(k):
            coeffs[j] = (coeffs[j] + force * w) % q
            w = (w * oq) % q

        # Collective energy  -- sum of squares in GF(q)
        e_new = 0
        for j in range(n):
            e_new += int(position[j] % q) * int(position[j] % q)
        e_new = e_new % q

        # Release detection
        if not released and r > 0 and e_new < energy:
            released = True
            omega2 = np.array([(int(position[j]) % (q - 1)) + 1
                               for j in range(n)], dtype=object)

        energy = e_new

    # Fallback release
    if not released or omega2 is None:
        omega2 = np.array([(int(position[j]) % (q - 1)) + 1
                           for j in range(n)], dtype=object)

    # ── Dreidel Phase (Vandermonde evaluation) ────────────────────
    V = np.zeros((k, k), dtype=object)
    for i in range(k):
        V[i, 0] = 1
        for j in range(1, k):
            V[i, j] = (int(V[i, j - 1]) * int(omega2[i])) % q

    output = np.zeros((k, n), dtype=object)
    for i in range(k):
        for j in range(n):
            s = 0
            for m in range(k):
                s += int(V[i, m]) * int(coeffs[m, j])
            output[i, j] = s % q

    # ── Pack output ──────────────────────────────────────────────
    # The measurement IS the output. No XOR fold  -- take the first
    # 128 bits of the flattened Vandermonde result directly.
    # k×n elements × 32 bits each. First 4 elements = 128 bits.
    flat_out = output.flatten()
    bits_per = q.bit_length()  # 32
    result = 0
    for i in range(min(4, len(flat_out))):
        result |= (int(flat_out[i]) & 0xFFFFFFFF) << (bits_per * i)
    return result


def dreidel_hash_v11_hex(data, **kwargs) -> str:
    h = dreidel_hash_v11(data, **kwargs)
    return format(h, "032x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v11({data!r}) = {dreidel_hash_v11_hex(data)}")
