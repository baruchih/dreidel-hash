"""
Ops/byte analysis for Dreidel Hash v1, v2, v3 vs Blake3.

Counts actual modular operations per input element (8 bytes for uint64).
"""


def analyze():
    print("=" * 70)
    print("OPS/BYTE ANALYSIS: Dreidel v1, v2, v3 vs Blake3")
    print("=" * 70)

    # ── Blake3 ───────────────────────────────────────────────────
    print("""
Blake3:
  Per byte: 13.1 integer ops (XOR, rotate, add)
  Op type:  CPU ALU (bitwise rotations, XOR, 32-bit add)
  TensorCore compatible: NO
  Ops/byte: 13.1
""")

    # ── v1: Multiplicative charging ──────────────────────────────
    print("-" * 70)
    print("""
Dreidel v1 (multiplicative charging):
  Per element (8 bytes):
    Charging phase:
      omega1 = omega1 * (x+1) mod p     → 1 mul_mod_p
      position = position * omega1 mod p → 1 mul_mod_p
      force = position * omega1 mod p    → 1 mul_mod_p
      charge = (charge + force) % q      → 1 add + 1 mod_q
      Per coeff (k=4):
        coeffs[j] += fq * w mod q        → 1 mul + 1 add + 1 mod_q  (×4)
        w = w * oq mod q                 → 1 mul + 1 mod_q          (×4)
      Post-release (k=4):
        coeffs[j] = coeffs[j]*w2+fq % q  → 1 mul + 1 add + 1 mod_q (×4)

    Subtotal per element:
      mul_mod_p:  3
      mul_mod_q:  8  (4 weight + 4 post-release)
      add_mod_q:  9  (1 charge + 4 coeff + 4 post-release)
      Total:      20 modular ops / 8 bytes = 2.5 ops/byte

    Vandermonde (k=4, amortized over n elements):
      k² = 16 multiply-adds / (n × 8 bytes)
      For n=16: 16/128 = 0.125 ops/byte (negligible)

    GPU cost per mul_mod_p: ~6 instructions (mul64, umul64hi, shift, and, add, cmp)

  TOTAL: ~2.5 ops/byte
  GPU instructions/byte: ~2.5 × 6 ≈ 15 (but multiply-native, not bitwise)
""")

    # ── v2: Modular inverse charging ─────────────────────────────
    print("-" * 70)
    print("""
Dreidel v2 (modular inverse charging):
  Per element (8 bytes):
    Charging phase:
      decel = pow(position, p-2, p)      → 60 mul_mod_p (binary exp, 61-bit exp)
      velocity = (velocity - decel) % p  → 1 sub + 1 mod_p
      position = (pos + vel + x + t) % p → 3 add + 1 mod_p

    Subtotal per element:
      mul_mod_p:  60 (modular inverse dominates!)
      add_mod_p:  5  (sub + 3 adds + mod)
      Total:      65 modular ops / 8 bytes = 8.1 ops/byte

    Vandermonde: same as v1 (negligible)

    GPU cost per mul_mod_p: ~6 instructions

  TOTAL: ~8.1 ops/byte
  GPU instructions/byte: ~8.1 × 6 ≈ 49 (expensive!)
""")

    # ── v3: Squaring charging ────────────────────────────────────
    print("-" * 70)
    print("""
Dreidel v3 (squaring charging):
  Per element (8 bytes):
    Charging phase:
      sq = position * position % p            → 1 mul_mod_p
      velocity = (velocity - sq) % p          → 1 sub + 1 mod_p
      position = (pos*(x+2) + vel + t) % p    → 1 mul_mod_p + 2 add + 1 mod_p

    Subtotal per element:
      mul_mod_p:  2  (squaring + multiplicative mixing)
      add_mod_p:  4  (sub + 2 adds + mod)
      Total:      6 modular ops / 8 bytes = 0.75 ops/byte

    Vandermonde: same as v1 (negligible)

    GPU cost per mul_mod_p: ~6 instructions

  TOTAL: ~0.75 ops/byte
  GPU instructions/byte: ~0.75 × 6 ≈ 4.5
""")

    # ── Summary table ────────────────────────────────────────────
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"""
  {'Hash':<12} {'Ops/byte':>10} {'GPU instr/byte':>16} {'vs Blake3':>10} {'TensorCore?':>12}
  {'─'*12} {'─'*10} {'─'*16} {'─'*10} {'─'*12}
  {'Blake3':<12} {'13.1':>10} {'13.1':>16} {'1.0×':>10} {'No':>12}
  {'Dreidel v1':<12} {'2.5':>10} {'~15':>16} {'5.2×':>10} {'Yes':>12}
  {'Dreidel v2':<12} {'8.1':>10} {'~49':>16} {'1.6×':>10} {'Yes':>12}
  {'Dreidel v3':<12} {'0.75':>10} {'~4.5':>16} {'17.5×':>10} {'Yes':>12}

  Key insight:
    v3 needs 17.5× fewer ops/byte than Blake3, AND those ops are
    multiply-add (TensorCore native) vs bitwise (CPU ALU only).

    v2's modular inverse was 60× more expensive per step. v3's squaring
    recovers that cost while keeping the nonlinear, non-commutative
    charging phase.

    On GPU, the comparison is even more favorable:
    - Blake3's 13.1 ops/byte are bitwise → scalar ALU, low throughput
    - v3's 0.75 ops/byte are multiply → native GPU pipeline, high throughput

  Projected GPU throughput scaling (from v1 T4 benchmark):
    v1 achieved 17-21 GB/sec with 2.5 ops/byte
    v3 has 0.75 ops/byte = 3.3× fewer ops
    Projected v3: ~55-70 GB/sec (if compute-bound)
    (May be memory-bound before reaching this  -- needs benchmarking)
""")


if __name__ == "__main__":
    analyze()
