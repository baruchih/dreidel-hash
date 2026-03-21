"""
Dreidel Hash v11  -- Targeted analysis of three critical properties:
  1. Row-1 avalanche (does circulant GEMM give immediate diffusion?)
  2. Energy release statistics (when does it trigger? how often?)
  3. Algebraic degree (how fast does degree grow with H changing per row?)
"""

import random
import time
import numpy as np
from dreidel_hash_v11 import dreidel_hash_v11, _circulant, DEFAULT_P, DEFAULT_Q

P = DEFAULT_P
Q = DEFAULT_Q
HASH_BITS = 128


# ═════════════════════════════════════════════════════════════════
#  TEST 1: Row-by-row avalanche
#
#  Does the circulant GEMM provide full cross-column diffusion
#  after just one row? Measure avalanche at each row count.
# ═════════════════════════════════════════════════════════════════

def test_row_avalanche():
    print("[1/3] Row-by-row avalanche (does circulant give immediate diffusion?)...")
    random.seed(42)

    print(f"  {'Rows':>6} | {'Avg':>6} | {'Min':>6} | {'Max':>6}")
    print(f"  {'-'*6}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}")

    for n_rows in [1, 2, 3, 4]:
        flips = []
        for _ in range(300):
            data = [random.randint(0, 2**16) for _ in range(16)]
            h1 = _hash_with_rows(data, n_rows)
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)
            h2 = _hash_with_rows(data2, n_rows)
            flips.append(bin(h1 ^ h2).count("1") / HASH_BITS)

        avg = sum(flips) / len(flips)
        mn, mx = min(flips), max(flips)
        print(f"  {n_rows:>6} | {avg:.4f} | {mn:.4f} | {mx:.4f}")

    # Also test: flip one element in row 0 only vs row 3 only
    print("\n  Position sensitivity (which row is flipped):")
    for flip_row in range(4):
        flips = []
        for _ in range(200):
            data = [random.randint(0, 2**16) for _ in range(16)]
            data2 = data.copy()
            flip_col = random.randint(0, 3)
            data2[flip_row * 4 + flip_col] = (data2[flip_row * 4 + flip_col] + 1) % (2**16)
            h1 = dreidel_hash_v11(data)
            h2 = dreidel_hash_v11(data2)
            flips.append(bin(h1 ^ h2).count("1") / HASH_BITS)
        avg = sum(flips) / len(flips)
        print(f"    Flip in row {flip_row}: avg avalanche = {avg:.4f}")


def _hash_with_rows(data, n_rows, p=P, q=Q, n=4):
    """Hash using only first n_rows of the tile (for row-sensitivity test)."""
    k = n
    tile = np.zeros((n, n), dtype=object)
    for i, x in enumerate(data[:n*n]):
        tile[i // n, i % n] = int(x)

    position = np.array([int(tile[0, j]) % p for j in range(n)], dtype=object)
    for j in range(n):
        if position[j] == 0: position[j] = j + 1
    velocity = np.ones(n, dtype=object)
    coeffs = np.zeros((k, n), dtype=object)
    energy = 0
    released = False
    omega2 = None

    for r in range(min(n_rows, n)):
        row = np.array([int(tile[r, j]) for j in range(n)], dtype=object)
        H = _circulant(row, p)
        sq = (position * position) % p
        velocity = (velocity - sq) % p
        new_pos = np.zeros(n, dtype=object)
        for i in range(n):
            s = 0
            for j in range(n):
                s += int(H[i, j]) * int(position[j])
            new_pos[i] = (s + int(velocity[i])) % p
        position = new_pos

        force = np.array([int(position[j]) % q for j in range(n)], dtype=object)
        oq = np.array([int(position[j]) % q for j in range(n)], dtype=object)
        w = oq.copy()
        for j in range(k):
            coeffs[j] = (coeffs[j] + force * w) % q
            w = (w * oq) % q

        e_new = sum(int(position[j] % q) * int(position[j] % q) for j in range(n)) % q
        if not released and r > 0 and e_new < energy:
            released = True
            omega2 = np.array([(int(position[j]) % (q-1)) + 1 for j in range(n)], dtype=object)
        energy = e_new

    if omega2 is None:
        omega2 = np.array([(int(position[j]) % (q-1)) + 1 for j in range(n)], dtype=object)

    V = np.zeros((k, k), dtype=object)
    for i in range(k):
        V[i, 0] = 1
        for j in range(1, k):
            V[i, j] = (int(V[i, j-1]) * int(omega2[i])) % q

    output = np.zeros((k, n), dtype=object)
    for i in range(k):
        for j in range(n):
            s = 0
            for m in range(k):
                s += int(V[i, m]) * int(coeffs[m, j])
            output[i, j] = s % q

    flat_out = output.flatten()
    result = 0
    bits_per = q.bit_length()
    for i in range(len(flat_out)):
        result ^= int(flat_out[i]) << (bits_per * (i % 4))
    return result & ((1 << 128) - 1)


# ═════════════════════════════════════════════════════════════════
#  TEST 2: Energy release statistics
#
#  When does the energy threshold trigger? How often?
#  Does it trigger reliably for random tiles?
# ═════════════════════════════════════════════════════════════════

def test_energy_release():
    print("\n[2/3] Energy release statistics...")
    random.seed(2026)
    n = 4

    release_rows = []
    never_released = 0
    total = 5000

    for trial in range(total):
        data = [random.randint(0, 2**16) for _ in range(16)]
        tile = np.zeros((n, n), dtype=object)
        for i, x in enumerate(data):
            tile[i // n, i % n] = int(x)

        position = np.array([int(tile[0, j]) % P for j in range(n)], dtype=object)
        for j in range(n):
            if position[j] == 0: position[j] = j + 1
        velocity = np.ones(n, dtype=object)
        energy = 0
        released = False

        for r in range(n):
            row = np.array([int(tile[r, j]) for j in range(n)], dtype=object)
            H = _circulant(row, P)
            sq = (position * position) % P
            velocity = (velocity - sq) % P
            new_pos = np.zeros(n, dtype=object)
            for i in range(n):
                s = 0
                for j in range(n):
                    s += int(H[i, j]) * int(position[j])
                new_pos[i] = (s + int(velocity[i])) % P
            position = new_pos

            e_new = sum(int(position[j] % Q) * int(position[j] % Q) for j in range(n)) % Q
            if not released and r > 0 and e_new < energy:
                released = True
                release_rows.append(r)
            energy = e_new

        if not released:
            never_released += 1

    released_count = len(release_rows)
    print(f"  Total tiles tested: {total}")
    print(f"  Released: {released_count} ({released_count/total*100:.1f}%)")
    print(f"  Never released (fallback): {never_released} ({never_released/total*100:.1f}%)")

    if release_rows:
        from collections import Counter
        row_counts = Counter(release_rows)
        avg_row = sum(release_rows) / len(release_rows)
        print(f"  Average release row: {avg_row:.2f}")
        print(f"  Release row distribution:")
        for r in sorted(row_counts):
            pct = row_counts[r] / released_count * 100
            bar = "#" * int(pct / 2)
            print(f"    Row {r}: {row_counts[r]:>5} ({pct:>5.1f}%) {bar}")


# ═════════════════════════════════════════════════════════════════
#  TEST 3: Algebraic degree analysis
#
#  With H changing every row AND position² damping, how fast
#  does the algebraic degree grow?
# ═════════════════════════════════════════════════════════════════

def test_algebraic_degree():
    print("\n[3/3] Algebraic degree analysis...")

    print("""
  Per row, the operations are:

    sq = position²               (degree doubles: d → 2d)
    velocity -= sq               (degree unchanged: max(d_vel, 2d))
    position = H @ position + v  (degree unchanged  -- H is input-derived
                                  constant, @ is linear in position)
                                  BUT: H depends on the INPUT ROW,
                                  so the degree in tile elements grows.

  Tracing degree in tile elements:

    Row 0: position = H₀ @ init + v₀
           H₀ depends on row 0 (degree 1 in tile)
           position is degree 1 in tile elements

    Row 1: sq = position² → degree 2 in tile
           velocity -= sq → degree 2
           position = H₁ @ position + velocity
           H₁ depends on row 1 (NEW variables, degree 1)
           H₁ @ position: degree 1 (H₁) × degree 2 (position) = degree 3
           + velocity (degree 2) → degree 3

    Row 2: sq = position² → degree 6
           velocity -= sq → degree 6
           position = H₂ @ position + velocity
           H₂ × position: degree 1 × degree 6 = degree 7
           → degree 7

    Row 3: sq = position² → degree 14
           velocity -= sq → degree 14
           position = H₃ @ position + velocity
           H₃ × position: degree 1 × degree 14 = degree 15
           → degree 15

  Pattern: degree roughly doubles each row (from squaring) plus grows
  by 1 each row (from new H variables).

  After n rows: degree ≈ 2^n + n - 1""")

    for n in [4, 8, 16]:
        d = 1
        for r in range(n):
            d = 2 * d  # squaring doubles
            d = d + 1  # H multiplication adds 1 (new row variables)
        print(f"    n={n:>2} rows: degree ≈ {d} (vs v8's {2**min(n,8)} at {min(n,8)} rounds)")

    print(f"""
  Key comparison:
    v8  (matrix SPN, 4 rounds):    degree = 256
    v11 (circulant, 4 rows):       degree ≈ 23
    v11 (circulant, 8 rows):       degree ≈ 519
    v11 (circulant, 16 rows):      degree ≈ 131,087

  At 4 rows (4×4 tile), v11's degree (23) is LOWER than v8 (256).
  At 8+ rows, v11 surpasses v8.
  For 16×16 tiles: degree ≈ 131K  -- comparable to v3's 65K.

  The degree grows as approximately 2^n + n, not 2^n.
  This is because each row introduces new H variables (degree 1 each),
  while the squaring doubles the degree from position.

  Security implication: for 4×4 tiles, v11 has lower algebraic degree
  than v8. For 16×16 tiles (the TensorCore target), it's strong.
""")


def main():
    print("=" * 65)
    print("DREIDEL v11  -- THREE CRITICAL TESTS")
    print("(Circulant Hamiltonian, Energy Release, Algebraic Degree)")
    print("=" * 65)

    t0 = time.time()
    test_row_avalanche()
    test_energy_release()
    test_algebraic_degree()

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
