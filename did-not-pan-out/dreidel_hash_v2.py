"""
Dreidel Hash v2  -- Damped Oscillator Charging Phase

Key change from v1: the charging phase uses a damped oscillator model
with modular inverse (decel = position⁻¹ mod p) instead of the purely
multiplicative chain. This breaks commutativity, adds nonlinearity via
discrete-log-hard inversion, and introduces a hidden velocity state.

Phase 1 (Charging): Damped oscillator in GF(p)  -- position/velocity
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


def dreidel_hash_v2(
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

    # ── Phase 1: Charging (damped oscillator in GF(p)) ───────────
    #
    # position: observable state on the big circle
    # velocity: hidden second state (never directly visible in output)
    # decel:    modular inverse of position  -- nonlinear, discrete-log hard
    #
    # At each step:
    #   decel    = position⁻¹ mod p       (Fermat's little theorem)
    #   velocity = velocity - decel mod p  (damping)
    #   position = position + velocity + x + t mod p  (input + index mixing)

    position = elements[0] % p or 1
    velocity = 1
    coeffs = []

    for t, x in enumerate(elements):
        decel = pow(position, p - 2, p)            # position⁻¹ mod p
        velocity = (velocity - decel) % p
        position = (position + velocity + x + t) % p

        coeffs.append(position % q)

    # ── Phase 2: Release ─────────────────────────────────────────
    #
    # ω₂ derived from final charging state
    # Coefficient vector = last k charging outputs

    omega2 = coeffs[-1] % (q - 1) + 1              # ω₂ ∈ {1, …, q-1}
    coeff_vec = coeffs[-k:]                         # last k positions

    # Pad if input shorter than k elements
    while len(coeff_vec) < k:
        coeff_vec.insert(0, 0)

    # ── Phase 3: Dreidel (Vandermonde evaluation in GF(q)) ───────
    #
    # eval_points = [ω₂¹, ω₂², …, ω₂ᵏ]
    # V[i][j] = eval_points[i]^j
    # output = V × coeff_vec  mod q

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


def dreidel_hash_v2_hex(data, **kwargs) -> str:
    q = kwargs.get("q", DEFAULT_Q)
    k = kwargs.get("k", DEFAULT_K)
    h = dreidel_hash_v2(data, **kwargs)
    hex_width = (q.bit_length() * k + 3) // 4
    return format(h, f"0{hex_width}x")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <text>")
        sys.exit(1)
    data = " ".join(sys.argv[1:])
    print(f"dreidel_v2({data!r}) = {dreidel_hash_v2_hex(data)}")
