"""Benchmark: Dreidel Hash vs Blake3 vs Blake2b  -- Python baseline."""

import hashlib
import random
import struct
import time

import blake3

from dreidel_hash import dreidel_hash, dreidel_hash_bytes

# ── Helpers ──────────────────────────────────────────────────────

def tile_to_bytes(tile):
    """Pack a list of ints into bytes (for Blake)."""
    return struct.pack(f">{len(tile)}Q", *tile)


def benchmark(fn, data_gen, n_iters, label):
    """Time a hash function over n_iters calls."""
    # Warm up
    for _ in range(min(100, n_iters)):
        fn(data_gen())

    t0 = time.perf_counter()
    for _ in range(n_iters):
        fn(data_gen())
    elapsed = time.perf_counter() - t0
    return elapsed


# ── Benchmark configurations ────────────────────────────────────

CONFIGS = [
    ("4×4 tile (16 ints, 128 bytes)", 16, 128),
    ("8×8 tile (64 ints, 512 bytes)", 64, 512),
    ("16×16 tile (256 ints, 2048 bytes)", 256, 2048),
    ("32×32 tile (1024 ints, 8192 bytes)", 1024, 8192),
]

N_ITERS = {128: 5000, 512: 2000, 2048: 500, 8192: 200}


def main():
    random.seed(42)

    print("=" * 70)
    print("BENCHMARK: Dreidel Hash vs Blake3 vs Blake2b (Python, single-thread)")
    print("=" * 70)

    for label, n_ints, n_bytes in CONFIGS:
        iters = N_ITERS[n_bytes]

        print(f"\n{'─' * 70}")
        print(f"  {label}  ({iters} iterations)")
        print(f"{'─' * 70}")

        # Data generator
        def gen(n=n_ints):
            return [random.randint(0, 2**32) for _ in range(n)]

        # Pre-generate data for fair comparison
        all_data = [gen() for _ in range(iters)]
        all_bytes = [tile_to_bytes(d) for d in all_data]

        # Dreidel
        idx = [0]
        def dreidel_fn(d=None):
            i = idx[0]; idx[0] += 1
            return dreidel_hash(all_data[i % iters])

        idx[0] = 0
        t0 = time.perf_counter()
        for i in range(iters):
            dreidel_hash(all_data[i])
        dreidel_time = time.perf_counter() - t0

        # Blake3
        t0 = time.perf_counter()
        for i in range(iters):
            blake3.blake3(all_bytes[i]).digest()
        blake3_time = time.perf_counter() - t0

        # Blake2b (128-bit output for fair comparison)
        t0 = time.perf_counter()
        for i in range(iters):
            hashlib.blake2b(all_bytes[i], digest_size=16).digest()
        blake2b_time = time.perf_counter() - t0

        # Results
        dreidel_hps = iters / dreidel_time
        blake3_hps = iters / blake3_time
        blake2b_hps = iters / blake2b_time

        dreidel_bps = (n_bytes * iters) / dreidel_time
        blake3_bps = (n_bytes * iters) / blake3_time
        blake2b_bps = (n_bytes * iters) / blake2b_time

        print(f"  {'Hash':<12} {'Time (s)':>10} {'Hashes/s':>12} {'MB/s':>10} {'vs Blake3':>10}")
        print(f"  {'─'*12} {'─'*10} {'─'*12} {'─'*10} {'─'*10}")
        print(f"  {'Dreidel':<12} {dreidel_time:>10.4f} {dreidel_hps:>12.0f} {dreidel_bps/1e6:>10.2f} {blake3_hps/dreidel_hps:>9.1f}x")
        print(f"  {'Blake3':<12} {blake3_time:>10.4f} {blake3_hps:>12.0f} {blake3_bps/1e6:>10.2f} {'1.0x':>10}")
        print(f"  {'Blake2b':<12} {blake2b_time:>10.4f} {blake2b_hps:>12.0f} {blake2b_bps/1e6:>10.2f} {blake3_hps/blake2b_hps:>9.1f}x")

    # ── Ops/byte analysis ────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("THEORETICAL OPS/BYTE COMPARISON")
    print(f"{'=' * 70}")
    print("""
  Blake3:
    13.1 integer ops/byte (bitwise rotations, XOR, additions)
    Operations: CPU-native (ALU, not TensorCore)

  Dreidel Hash (charging phase, per input element = 8 bytes):
    - 3 modular multiplications in GF(p):  ω₁×(x+1), P×ω₁, P×ω₁     → 3 mults
    - 1 modular addition in GF(q):         C+F                         → 1 add
    - k modular multiply-adds for coeffs:  fq×w, coeffs[j]+...        → 2k mults+adds
    - k post-release multiply-adds:        coeffs[j]×ω₂+fq            → 2k mults+adds
    Total per element: 3 + 1 + 4k ops  (k=4 → 20 ops / 8 bytes = 2.5 ops/byte)

  Dreidel Hash (dreidel phase, amortized over all input):
    - k² multiply-adds for Vandermonde:  16 ops (k=4)
    Total: 16 ops / (n × 8 bytes)  (negligible for n > 4)

  Dreidel total: ~2.5 ops/byte  (all matrix-multiply-compatible)
  Blake3:        ~13.1 ops/byte (CPU bitwise ops, NOT TensorCore-native)

  Key insight: ops/byte comparison is secondary.
  The real win is that Dreidel ops are TensorCore-native (multiply-add),
  while Blake3 ops require leaving TensorCore for scalar ALU.
""")


if __name__ == "__main__":
    main()
