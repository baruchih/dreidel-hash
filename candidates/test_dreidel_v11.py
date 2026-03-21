"""Property tests + deep analysis for Dreidel Hash v11."""

import random
import time
import unittest
import numpy as np

from dreidel_hash_v11 import dreidel_hash_v11, dreidel_hash_v11_hex

HASH_BITS = 128


class TestDeterminism(unittest.TestCase):
    def test_list(self):
        for d in [list(range(16)), [0]*16, [255]*16]:
            self.assertEqual(dreidel_hash_v11(d), dreidel_hash_v11(d))

    def test_string(self):
        for s in ["hello", "dreidel"]:
            self.assertEqual(dreidel_hash_v11(s), dreidel_hash_v11(s))

    def test_numpy(self):
        M = np.arange(16).reshape(4, 4)
        self.assertEqual(dreidel_hash_v11(M), dreidel_hash_v11(M))


class TestCollisionResistance(unittest.TestCase):
    def test_random(self):
        random.seed(123)
        hashes = set()
        for _ in range(500):
            data = [random.randint(0, 2**32) for _ in range(16)]
            hashes.add(dreidel_hash_v11(data))
        self.assertEqual(len(hashes), 500)

    def test_sequential(self):
        hashes = [dreidel_hash_v11([i]) for i in range(500)]
        self.assertEqual(len(set(hashes)), 500)

    def test_near_inputs(self):
        base = list(range(16))
        h_base = dreidel_hash_v11(base)
        for i in range(16):
            mod = base.copy()
            mod[i] += 1
            self.assertNotEqual(dreidel_hash_v11(mod), h_base)


class TestCommutativity(unittest.TestCase):
    def test_swap(self):
        data = list(range(1, 17))
        h1 = dreidel_hash_v11(data)
        data2 = data.copy()
        data2[0], data2[1] = data2[1], data2[0]
        self.assertNotEqual(h1, dreidel_hash_v11(data2))

    def test_reverse(self):
        data = list(range(1, 17))
        self.assertNotEqual(dreidel_hash_v11(data), dreidel_hash_v11(data[::-1]))

    def test_permutations(self):
        data = list(range(1, 17))
        random.seed(99)
        perms = [data.copy()]
        for _ in range(19):
            p = data.copy()
            random.shuffle(p)
            perms.append(p)
        hashes = set(dreidel_hash_v11(p) for p in perms)
        self.assertEqual(len(hashes), len(perms))


class TestAvalanche(unittest.TestCase):
    def test_average(self):
        random.seed(999)
        flips = []
        for _ in range(500):
            data = [random.randint(0, 2**16) for _ in range(16)]
            h1 = dreidel_hash_v11(data)
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)
            h2 = dreidel_hash_v11(data2)
            flips.append(bin(h1 ^ h2).count("1"))

        avg = sum(flips) / len(flips)
        rate = avg / HASH_BITS
        mn = min(flips)
        print(f"\n  v11 avalanche: avg={rate:.3f} ({avg:.1f}/{HASH_BITS} bits), min={mn}")
        self.assertGreater(rate, 0.30)
        self.assertGreater(mn, 0)


class TestEdgeCases(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(dreidel_hash_v11([]), 0)

    def test_single(self):
        self.assertGreater(dreidel_hash_v11([42]), 0)

    def test_all_zeros(self):
        h = dreidel_hash_v11([0] * 16)
        self.assertIsInstance(h, int)

    def test_large_values(self):
        self.assertGreater(dreidel_hash_v11([2**60, 2**60 + 1]), 0)

    def test_oversized_input_raises(self):
        with self.assertRaises(ValueError):
            dreidel_hash_v11(list(range(100)))


class TestNoAliasing(unittest.TestCase):
    def test_no_small_field_alias(self):
        h0 = dreidel_hash_v11([0] * 16)
        h251 = dreidel_hash_v11([251] * 16)
        self.assertNotEqual(h0, h251)


class TestDeepAnalysis(unittest.TestCase):
    def test_analysis(self):
        print("\n" + "=" * 60)
        print("DREIDEL v11  -- DEEP ANALYSIS")
        print("=" * 60)

        # Per-bit avalanche
        print("\n  Per-bit avalanche (200 trials × 128 bits)...")
        t0 = time.time()
        random.seed(42)
        matrix = [[0] * HASH_BITS for _ in range(128)]
        for _ in range(200):
            data = [random.randint(0, 2**16) for _ in range(16)]
            h0 = dreidel_hash_v11(data)
            for byte_idx in range(16):
                for bit_idx in range(8):
                    ib = byte_idx * 8 + bit_idx
                    data2 = data.copy()
                    data2[byte_idx] ^= (1 << bit_idx)
                    h1 = dreidel_hash_v11(data2)
                    diff = h0 ^ h1
                    for ob in range(HASH_BITS):
                        if (diff >> ob) & 1:
                            matrix[ib][ob] += 1

        all_cells = [matrix[ib][ob] / 200 for ib in range(128) for ob in range(HASH_BITS)]
        avg = sum(all_cells) / len(all_cells)
        mn, mx = min(all_cells), max(all_cells)
        weak = sum(1 for c in all_cells if c < 0.30 or c > 0.70)
        print(f"    Cell mean: {avg:.4f}  (ideal: 0.5000)")
        print(f"    Cell range: [{mn:.4f}, {mx:.4f}]")
        print(f"    Weak cells: {weak}/{len(all_cells)}")
        print(f"    Time: {time.time()-t0:.1f}s")

        # Bit distribution
        print("\n  Bit distribution (5000 samples)...")
        t0 = time.time()
        bit_counts = [0] * HASH_BITS
        random.seed(789)
        for _ in range(5000):
            data = [random.randint(0, 2**32) for _ in range(16)]
            h = dreidel_hash_v11(data)
            for b in range(HASH_BITS):
                if (h >> b) & 1:
                    bit_counts[b] += 1
        probs = [c / 5000 for c in bit_counts]
        bp_avg = sum(probs) / len(probs)
        biased = sum(1 for b in probs if b < 0.45 or b > 0.55)
        print(f"    Mean P(bit=1): {bp_avg:.4f}")
        print(f"    Biased bits: {biased}/{HASH_BITS}")
        print(f"    Time: {time.time()-t0:.1f}s")

        # Collisions
        print("\n  Collision test (10000 random)...")
        t0 = time.time()
        hashes = {}; colls = 0
        random.seed(456)
        for i in range(10000):
            data = [random.randint(0, 2**32) for _ in range(16)]
            h = dreidel_hash_v11(data)
            if h in hashes: colls += 1
            else: hashes[h] = i
        print(f"    Collisions: {colls}")
        print(f"    Time: {time.time()-t0:.1f}s")

        # Speed
        print("\n  Speed (50 hashes)...")
        from dreidel_hash_v3 import dreidel_hash_v3
        data_sets = [[random.randint(0, 2**16) for _ in range(16)] for _ in range(50)]
        t0 = time.perf_counter()
        for d in data_sets: dreidel_hash_v3(d)
        v3_t = time.perf_counter() - t0
        t0 = time.perf_counter()
        for d in data_sets: dreidel_hash_v11(d)
        v11_t = time.perf_counter() - t0
        print(f"    v3:  {v3_t*1000:.1f} ms")
        print(f"    v11: {v11_t*1000:.1f} ms  ({v11_t/v3_t:.1f}× v3)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
