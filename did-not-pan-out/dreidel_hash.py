"""
The Dreidel Hash  -- A TensorCore-Native Hash Function

Two-phase hash using Galois field rotations and Vandermonde evaluation.

Phase 1 (Charging): Absorbs input via compound rotation on GF(p),
         accumulating charge and polynomial coefficients in GF(q).
Phase 2 (Dreidel):  Evaluates polynomial via Vandermonde matrix
         multiplication over GF(q), producing fixed-size output.

Design document: uploads/dreidel_hash.md
Pearl Polymath Project  -- Challenge 5
"""

from typing import List, Union

# ── Default Parameters ───────────────────────────────────────────
# Big circle: Mersenne prime 2^61 - 1 (fast modular arithmetic on 64-bit)
DEFAULT_P = (1 << 61) - 1  # 2305843009213693951

# Small circle: largest prime < 2^32 (each output element = 32 bits)
DEFAULT_Q = 4294967291

# 4 evaluation points × 32 bits = 128-bit hash output
DEFAULT_K = 4


def _prepare_input(data) -> List[int]:
    """Normalize input data to a flat list of non-negative integers."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return list(bytes(data))
    if isinstance(data, str):
        return list(data.encode("utf-8"))
    # numpy ndarray
    try:
        import numpy as np

        if isinstance(data, np.ndarray):
            return [int(x) & 0xFFFFFFFFFFFFFFFF for x in data.flatten()]
    except ImportError:
        pass
    # generic iterable of ints
    if hasattr(data, "__iter__"):
        return [int(x) & 0xFFFFFFFFFFFFFFFF for x in data]
    raise TypeError(f"Cannot hash type {type(data).__name__}")


def dreidel_hash(
    data,
    *,
    p: int = DEFAULT_P,
    q: int = DEFAULT_Q,
    k: int = DEFAULT_K,
) -> int:
    """
    Compute the Dreidel Hash of input data.

    Args:
        data: Input to hash. Accepts bytes, str, list[int], or numpy array.
        p:    Big-circle prime (GF(p)).  Must satisfy p > q.
        q:    Small-circle prime (GF(q)).
        k:    Number of Vandermonde evaluation points (sets output width).

    Returns:
        Integer hash value of k × ceil(log₂(q)) bits (128 for defaults).
    """
    elements = _prepare_input(data)
    n = len(elements)
    if n == 0:
        return 0

    # ── Phase 1: Charging (big circle, GF(p)) ───────────────────
    #
    # ω₁ drives the rotation speed on the big circle.
    # P  tracks position.
    # F  is the "force vector" (perpendicular to P).
    # C  accumulates charge in GF(q); its first wrap-around sets ω₂.
    # coeffs[] will become the polynomial fed to the Vandermonde.

    omega1 = elements[0] % p or 1          # never zero
    position = omega1                       # P
    charge = 0                              # C  (in GF(q))
    omega2 = None                           # set on first wrap
    coeffs = [0] * k

    for x in elements:
        # Rotation update  -- (x+1) ≥ 1 keeps ω₁ ≠ 0
        omega1 = (omega1 * ((x % p) + 1)) % p

        # Position & force
        position = (position * omega1) % p
        force = (position * omega1) % p     # F = P·ω₁  (quadratic in ω₁)

        # Charge accumulation in the small field
        raw = charge + force
        charge = raw % q

        # Release condition: first time raw charge ≥ q  (wrap-around)
        if omega2 is None and raw >= q:
            omega2 = charge % (q - 1) + 1   # ω₂ ∈ {1, …, q−1}

        # ── Coefficient building ─────────────────────────────────
        # Each coefficient j accumulates force weighted by ω₁^(j+1) mod q,
        # so every coefficient depends on all inputs but with a different
        # "frequency", echoing the epicycle idea from the design doc.
        fq = force % q
        oq = omega1 % q
        w = oq                              # w = ω₁^1 mod q
        for j in range(k):
            coeffs[j] = (coeffs[j] + fq * w) % q
            w = w * oq % q                  # w = ω₁^(j+2) for next iter

        # Post-release absorption: the dreidel keeps feeling the big circle.
        # Multiplicative mixing via ω₂ + additive force injection.
        if omega2 is not None:
            for j in range(k):
                coeffs[j] = (coeffs[j] * omega2 + fq) % q

    # Fallback release (input too small to wrap charge around q)
    if omega2 is None:
        omega2 = charge % (q - 1) + 1

    # ── Phase 2: Dreidel (small circle, Vandermonde evaluation) ──
    #
    # Evaluation points are consecutive powers of ω₂:
    #   x_i = ω₂^(i+1)   for i ∈ {0, …, k−1}
    #
    # The Vandermonde matrix V has V[i][j] = x_i^j.
    # Output = V × coeffs  (mod q).

    eval_points = [pow(omega2, i + 1, q) for i in range(k)]

    output = []
    for ep in eval_points:
        val = 0
        ep_pow = 1                          # ep^0
        for j in range(k):
            val = (val + ep_pow * coeffs[j]) % q
            ep_pow = ep_pow * ep % q
        output.append(val)

    # ── Pack into a single integer ───────────────────────────────
    bits = q.bit_length()                   # 32 for default q
    result = 0
    for i, v in enumerate(output):
        result |= v << (bits * i)
    return result


def dreidel_hash_hex(data, **kwargs) -> str:
    """Return the Dreidel Hash as a zero-padded hex string."""
    q = kwargs.get("q", DEFAULT_Q)
    k = kwargs.get("k", DEFAULT_K)
    h = dreidel_hash(data, **kwargs)
    hex_width = (q.bit_length() * k + 3) // 4
    return format(h, f"0{hex_width}x")


def dreidel_hash_bytes(data, **kwargs) -> bytes:
    """Return the Dreidel Hash as bytes (big-endian)."""
    q = kwargs.get("q", DEFAULT_Q)
    k = kwargs.get("k", DEFAULT_K)
    h = dreidel_hash(data, **kwargs)
    byte_width = (q.bit_length() * k + 7) // 8
    return h.to_bytes(byte_width, "big")


# ── CLI ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        print(f"       echo -n data | python {sys.argv[0]} -")
        sys.exit(1)

    if sys.argv[1] == "-":
        data = sys.stdin.buffer.read()
    else:
        data = " ".join(sys.argv[1:])

    h = dreidel_hash_hex(data)
    print(f"dreidel({data!r}) = {h}")
