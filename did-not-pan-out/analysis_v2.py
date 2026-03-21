"""Deep statistical analysis of Dreidel Hash v2."""

import random
import time
from collections import Counter
from dreidel_hash_v2 import dreidel_hash_v2, DEFAULT_Q, DEFAULT_K

HASH_BITS = DEFAULT_Q.bit_length() * DEFAULT_K  # 128
random.seed(2026)


def avalanche_matrix(n_trials=500, input_len=16):
    input_bits = input_len * 8
    matrix = [[0] * HASH_BITS for _ in range(input_bits)]

    for _ in range(n_trials):
        data = [random.randint(0, 255) for _ in range(input_len)]
        h0 = dreidel_hash_v2(data)

        for byte_idx in range(input_len):
            for bit_idx in range(8):
                ib = byte_idx * 8 + bit_idx
                flipped = data.copy()
                flipped[byte_idx] ^= (1 << bit_idx)
                h1 = dreidel_hash_v2(flipped)
                diff = h0 ^ h1
                for ob in range(HASH_BITS):
                    if (diff >> ob) & 1:
                        matrix[ib][ob] += 1

    for ib in range(input_bits):
        for ob in range(HASH_BITS):
            matrix[ib][ob] /= n_trials

    return matrix


def avalanche_stats(n_trials=10000, input_len=16):
    rates = []
    for _ in range(n_trials):
        data = [random.randint(0, 2**16) for _ in range(input_len)]
        h1 = dreidel_hash_v2(data)

        idx = random.randint(0, input_len - 1)
        data2 = data.copy()
        data2[idx] = (data2[idx] + 1) % (2**16)
        h2 = dreidel_hash_v2(data2)

        flipped = bin(h1 ^ h2).count("1")
        rates.append(flipped / HASH_BITS)

    return rates


def collision_test(n_samples=50000, input_len=16):
    hashes = {}
    collisions = 0
    for i in range(n_samples):
        data = tuple(random.randint(0, 2**32) for _ in range(input_len))
        h = dreidel_hash_v2(list(data))
        if h in hashes:
            collisions += 1
            print(f"  COLLISION: input {i} matches input {hashes[h]}")
        else:
            hashes[h] = i
    return collisions


def distribution_test(n_samples=10000):
    bit_counts = [0] * HASH_BITS
    for _ in range(n_samples):
        data = [random.randint(0, 2**32) for _ in range(16)]
        h = dreidel_hash_v2(data)
        for b in range(HASH_BITS):
            if (h >> b) & 1:
                bit_counts[b] += 1
    return [c / n_samples for c in bit_counts]


def input_size_sensitivity(sizes=(1, 2, 4, 8, 16, 32, 64, 128)):
    results = {}
    for sz in sizes:
        rates = []
        for _ in range(500):
            data = [random.randint(0, 255) for _ in range(sz)]
            h1 = dreidel_hash_v2(data)
            idx = random.randint(0, sz - 1)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % 256
            h2 = dreidel_hash_v2(data2)
            flipped = bin(h1 ^ h2).count("1")
            rates.append(flipped / HASH_BITS)
        avg = sum(rates) / len(rates)
        mn = min(rates)
        mx = max(rates)
        results[sz] = (avg, mn, mx)
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("DREIDEL HASH v2  -- DEEP STATISTICAL ANALYSIS")
    print("=" * 60)

    # 1. Avalanche
    print("\n[1/5] Avalanche test (10,000 trials)...")
    t0 = time.time()
    rates = avalanche_stats(10000)
    avg = sum(rates) / len(rates)
    std = (sum((r - avg) ** 2 for r in rates) / len(rates)) ** 0.5
    mn, mx = min(rates), max(rates)
    t1 = time.time()
    print(f"  Mean:  {avg:.4f}  (ideal: 0.5000)")
    print(f"  Std:   {std:.4f}")
    print(f"  Min:   {mn:.4f}  Max: {mx:.4f}")
    print(f"  Time:  {t1-t0:.1f}s")

    buckets = Counter()
    for r in rates:
        bucket = round(r, 1)
        buckets[bucket] += 1
    print("  Distribution:")
    for b in sorted(buckets):
        bar = "#" * (buckets[b] * 60 // max(buckets.values()))
        print(f"    {b:.1f} | {bar} ({buckets[b]})")

    # 2. Per-bit avalanche matrix
    print("\n[2/5] Per-bit avalanche matrix (500 trials × 128 input bits)...")
    t0 = time.time()
    mat = avalanche_matrix(n_trials=500, input_len=16)
    t1 = time.time()
    all_cells = [mat[ib][ob] for ib in range(len(mat)) for ob in range(HASH_BITS)]
    mat_avg = sum(all_cells) / len(all_cells)
    mat_min = min(all_cells)
    mat_max = max(all_cells)
    mat_std = (sum((c - mat_avg) ** 2 for c in all_cells) / len(all_cells)) ** 0.5
    print(f"  Cell mean: {mat_avg:.4f}  (ideal: 0.5000)")
    print(f"  Cell std:  {mat_std:.4f}")
    print(f"  Cell min:  {mat_min:.4f}  Cell max: {mat_max:.4f}")
    weak = sum(1 for c in all_cells if c < 0.30 or c > 0.70)
    print(f"  Weak cells (<0.30 or >0.70): {weak}/{len(all_cells)}")
    print(f"  Time:  {t1-t0:.1f}s")

    # 3. Bit distribution
    print("\n[3/5] Output bit distribution (10,000 samples)...")
    t0 = time.time()
    bit_probs = distribution_test(10000)
    t1 = time.time()
    bp_avg = sum(bit_probs) / len(bit_probs)
    bp_min = min(bit_probs)
    bp_max = max(bit_probs)
    bp_std = (sum((b - bp_avg) ** 2 for b in bit_probs) / len(bit_probs)) ** 0.5
    print(f"  Mean P(bit=1): {bp_avg:.4f}  (ideal: 0.5000)")
    print(f"  Std:           {bp_std:.4f}")
    print(f"  Min:           {bp_min:.4f}  Max: {bp_max:.4f}")
    biased = sum(1 for b in bit_probs if b < 0.45 or b > 0.55)
    print(f"  Biased bits (outside 0.45–0.55): {biased}/{HASH_BITS}")
    print(f"  Time:  {t1-t0:.1f}s")

    # 4. Collision test
    print("\n[4/5] Collision test (50,000 random inputs)...")
    t0 = time.time()
    colls = collision_test(50000)
    t1 = time.time()
    print(f"  Collisions: {colls}")
    print(f"  Time:  {t1-t0:.1f}s")

    # 5. Input size sensitivity
    print("\n[5/5] Avalanche by input size (500 trials each)...")
    t0 = time.time()
    size_results = input_size_sensitivity()
    t1 = time.time()
    print(f"  {'Size':>6} | {'Avg':>6} | {'Min':>6} | {'Max':>6}")
    print(f"  {'-'*6}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}")
    for sz in sorted(size_results):
        a, mn, mx = size_results[sz]
        print(f"  {sz:>6} | {a:.4f} | {mn:.4f} | {mx:.4f}")
    print(f"  Time:  {t1-t0:.1f}s")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
