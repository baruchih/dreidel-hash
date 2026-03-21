"""
Dreidel Hash v3  -- Squaring-based nonlinearity

Key change from v2: replaces pow(position, p-2, p) (60 multiplications)
with position² mod p (1 multiplication). Squaring is a 2-to-1 map in GF(p)
(quadratic residue), providing nonlinearity without invertibility, at 60×
lower cost per step.

Phase 1 (Charging): Damped oscillator with position² deceleration
Phase 2 (Release):  Derive ω₂ and select final coefficients
Phase 3 (Dreidel):  Vandermonde evaluation in GF(q)
"""

from typing import List

DEFAULT_P = (1 << 61) - 1  # Mersenne prime 2^61 - 1
DEFAULT_Q = 4294967291      # largest prime < 2^32
DEFAULT_K = 4               # 4 × 32 = 128-bit output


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


def dreidel_hash_v3(
    data,
    *,
    p: int = DEFAULT_P,
    q: int = DEFAULT_Q,
    k: int = DEFAULT_K,
) -> int:
    elements = _prepare_input(data)
    n = len(elements)
    if n == 0:
        return 0

    # ── Phase 1: Charging (damped oscillator, squaring nonlinearity) ──
    #
    # position² mod p is:
    #   - Nonlinear (2-to-1 map: can't distinguish x from p-x)
    #   - Non-invertible without knowing which square root
    #   - 1 multiplication instead of 60

    position = (elements[0] + 1) % p             # +1: always nonzero, unique per input
    velocity = 1
    coeffs = []

    for t, x in enumerate(elements):
        sq = position * position % p              # position² mod p
        velocity = (velocity - sq) % p            # damping via squaring
        position = (position * (x + 2) + velocity + t) % p  # multiplicative input mixing

        coeffs.append(position % q)

    # ── Phase 2: Release ─────────────────────────────────────────
    omega2 = coeffs[-1] % (q - 1) + 1
    coeff_vec = coeffs[-k:]

    while len(coeff_vec) < k:
        coeff_vec.insert(0, 0)

    # ── Phase 3: Dreidel (Vandermonde evaluation in GF(q)) ───────
    eval_points = [pow(omega2, i + 1, q) for i in range(k)]

    output = []
    for ep in eval_points:
        val = 0
        ep_pow = 1
        for j in range(k):
            val = (val + ep_pow * coeff_vec[j]) % q
            ep_pow = ep_pow * ep % q
        output.append(val)

    # ── Pack ──────────────────────────────────────────────────────
    bits = q.bit_length()
    result = 0
    for i, v in enumerate(output):
        result |= v << (bits * i)
    return result


def dreidel_hash_v3_hex(data, **kwargs) -> str:
    q = kwargs.get("q", DEFAULT_Q)
    k = kwargs.get("k", DEFAULT_K)
    h = dreidel_hash_v3(data, **kwargs)
    hex_width = (q.bit_length() * k + 3) // 4
    return format(h, f"0{hex_width}x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v3({data!r}) = {dreidel_hash_v3_hex(data)}")
