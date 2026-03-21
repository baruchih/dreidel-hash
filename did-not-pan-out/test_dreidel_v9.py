"""Property tests for Dreidel Hash v9  -- Particle Collider with Moving Magnet."""

import random
import time
import unittest
import numpy as np

from dreidel_hash_v9 import hash_v9, hash_v9_hex, PRIMES

HASH_BITS = 128
PRODUCT = 251 * 241 * 239 * 233  # 3365952247


class TestDeterminism(unittest.TestCase):
    def test_array(self):
        M = np.array([[3,1,5,2],[1,3,2,5],[3,1,4,1],[1,3,1,4]], dtype=np.int64)
        self.assertEqual(hash_v9(M), hash_v9(M))

    def test_list(self):
        data = list(range(16))
        self.assertEqual(hash_v9(data), hash_v9(data))

    def test_zeros(self):
        M = np.zeros((4,4), dtype=np.int64)
        self.assertEqual(hash_v9(M), hash_v9(M))


class TestFixedOutputSize(unittest.TestCase):
    def test_output_range(self):
        max_val = (1 << HASH_BITS) - 1
        random.seed(42)
        for _ in range(100):
            M = np.random.randint(0, 256, (4,4), dtype=np.int64)
            h = hash_v9(M)
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, max_val)

    def test_hex_length(self):
        M = np.ones((4,4), dtype=np.int64)
        self.assertEqual(len(hash_v9_hex(M)), 32)


class TestCollisionResistance(unittest.TestCase):
    def test_random_inputs(self):
        np.random.seed(123)
        hashes = set()
        for _ in range(500):
            M = np.random.randint(0, 256, (4,4), dtype=np.int64)
            hashes.add(hash_v9(M))
        self.assertEqual(len(hashes), 500)

    def test_sequential(self):
        hashes = set()
        for i in range(300):
            M = np.full((4,4), i, dtype=np.int64)
            hashes.add(hash_v9(M))
        self.assertEqual(len(hashes), 300)

    def test_near_inputs(self):
        M = np.arange(16, dtype=np.int64).reshape(4,4)
        h_base = hash_v9(M)
        for i in range(4):
            for j in range(4):
                M2 = M.copy()
                M2[i,j] += 1
                self.assertNotEqual(hash_v9(M2), h_base)

    def test_aliasing(self):
        M = np.arange(16, dtype=np.int64).reshape(4,4)
        h0 = hash_v9(M)
        for dist in [251, 60491]:
            M2 = (M + dist) % 256
            self.assertNotEqual(hash_v9(M2), h0, f"Aliased at dist={dist}")


class TestCommutativity(unittest.TestCase):
    def test_row_swap(self):
        M = np.arange(1, 17, dtype=np.int64).reshape(4,4)
        h1 = hash_v9(M)
        M2 = M[[1,0,2,3], :]
        self.assertNotEqual(hash_v9(M2), h1)

    def test_col_swap(self):
        M = np.arange(1, 17, dtype=np.int64).reshape(4,4)
        h1 = hash_v9(M)
        M2 = M[:, [1,0,2,3]]
        self.assertNotEqual(hash_v9(M2), h1)

    def test_transpose(self):
        M = np.arange(1, 17, dtype=np.int64).reshape(4,4)
        self.assertNotEqual(hash_v9(M), hash_v9(M.T))


class TestAvalanche(unittest.TestCase):
    def test_average(self):
        np.random.seed(999)
        flips = []
        for _ in range(300):
            M = np.random.randint(0, 256, (4,4), dtype=np.int64)
            i, j = random.randint(0,3), random.randint(0,3)
            M2 = M.copy()
            M2[i,j] = (M2[i,j] + 1) % 256
            h1, h2 = hash_v9(M), hash_v9(M2)
            flips.append(bin(h1 ^ h2).count("1"))

        avg = sum(flips) / len(flips)
        rate = avg / HASH_BITS
        print(f"\n  v9 avalanche: avg={rate:.3f} ({avg:.1f}/{HASH_BITS} bits), min={min(flips)}")
        self.assertGreater(rate, 0.30)
        self.assertGreater(min(flips), 0)


class TestEdgeCases(unittest.TestCase):
    def test_zero_tile(self):
        h = hash_v9(np.zeros((4,4), dtype=np.int64))
        self.assertGreater(h, 0)

    def test_identity_tile(self):
        h = hash_v9(np.eye(4, dtype=np.int64))
        self.assertGreater(h, 0)

    def test_max_values(self):
        h = hash_v9(np.full((4,4), 255, dtype=np.int64))
        self.assertGreater(h, 0)

    def test_single_value(self):
        h = hash_v9(np.array([42]))
        self.assertGreater(h, 0)


class TestDegenerate(unittest.TestCase):
    def test_singular_tile(self):
        M = np.array([[1,2,3,4],[2,4,6,8],[3,6,9,12],[4,8,12,16]], dtype=np.int64)
        h = hash_v9(M)
        self.assertGreater(h, 0)

    def test_nilpotent(self):
        M = np.array([[0,1,0,0],[0,0,1,0],[0,0,0,1],[0,0,0,0]], dtype=np.int64)
        h = hash_v9(M)
        self.assertGreater(h, 0)


class TestFieldDivergence(unittest.TestCase):
    """Real and Gaussian fields should produce completely different states."""
    def test_divergence(self):
        from dreidel_hash_v9 import hash_v9_single
        M = np.arange(16, dtype=np.int64).reshape(4,4)
        results = {p: hash_v9_single(M, p) for p in PRIMES}
        # All 4 states should be different
        states = [tuple(results[p]) for p in PRIMES]
        self.assertEqual(len(set(states)), 4)


class TestSpeedComparison(unittest.TestCase):
    def test_speed(self):
        from dreidel_hash_v8 import dreidel_hash_v8
        np.random.seed(42)
        tiles = [np.random.randint(0, 256, (4,4), dtype=np.int64) for _ in range(20)]
        data_lists = [t.flatten().tolist() for t in tiles]

        t0 = time.perf_counter()
        for d in data_lists: dreidel_hash_v8(d)
        v8_t = time.perf_counter() - t0

        t0 = time.perf_counter()
        for t in tiles: hash_v9(t)
        v9_t = time.perf_counter() - t0

        print(f"\n  Speed (20 × 4×4 hashes):")
        print(f"    v8: {v8_t*1000:.1f} ms")
        print(f"    v9: {v9_t*1000:.1f} ms  ({v9_t/v8_t:.1f}×)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
