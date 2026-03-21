"""Property tests for Dreidel Hash v4 + comparison with v1/v2/v3."""

import random
import time
import unittest

from dreidel_hash import dreidel_hash
from dreidel_hash_v3 import dreidel_hash_v3
from dreidel_hash_v4 import dreidel_hash_v4, dreidel_hash_v4_hex, FIELD, N

HASH_BITS = N * N * 8  # 128


class TestDeterminism(unittest.TestCase):
    def test_string(self):
        for s in ["hello", "world", "dreidel", "a" * 1000]:
            self.assertEqual(dreidel_hash_v4(s), dreidel_hash_v4(s))

    def test_bytes(self):
        self.assertEqual(dreidel_hash_v4(bytes(range(256))),
                         dreidel_hash_v4(bytes(range(256))))

    def test_int_list(self):
        data = list(range(100))
        self.assertEqual(dreidel_hash_v4(data), dreidel_hash_v4(data))


class TestFixedOutputSize(unittest.TestCase):
    def test_output_range(self):
        max_val = (1 << HASH_BITS) - 1
        random.seed(42)
        for _ in range(200):
            data = [random.randint(0, 2**32) for _ in range(16)]
            h = dreidel_hash_v4(data)
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, max_val)

    def test_hex_length(self):
        for s in ["hello", "world", "test123"]:
            self.assertEqual(len(dreidel_hash_v4_hex(s)), 32)


class TestCollisionResistance(unittest.TestCase):
    def test_random_inputs(self):
        random.seed(123)
        hashes = set()
        for _ in range(1000):
            data = [random.randint(0, 2**32) for _ in range(16)]
            hashes.add(dreidel_hash_v4(data))
        self.assertEqual(len(hashes), 1000)

    def test_sequential(self):
        # GF(251): inputs congruent mod 251 produce same matrix.
        # Test within one field period (0..250)  -- must be fully unique.
        hashes = [dreidel_hash_v4([i]) for i in range(FIELD)]
        self.assertEqual(len(set(hashes)), FIELD)

    def test_sequential_tiles(self):
        """16-element tiles with diverse values (no mod-251 aliasing)."""
        random.seed(42)
        hashes = set()
        for i in range(FIELD):
            # Each tile has elements spanning different residues mod 251
            tile = [(i + j * 37 + j * j) % FIELD for j in range(16)]
            hashes.add(dreidel_hash_v4(tile))
        self.assertEqual(len(hashes), FIELD)

    def test_near_inputs(self):
        base = list(range(16))
        h_base = dreidel_hash_v4(base)
        for i in range(16):
            modified = base.copy()
            modified[i] += 1
            self.assertNotEqual(dreidel_hash_v4(modified), h_base)


class TestCommutativity(unittest.TestCase):
    def test_swap(self):
        data = list(range(1, 17))
        h1 = dreidel_hash_v4(data)
        data2 = data.copy()
        data2[0], data2[1] = data2[1], data2[0]
        self.assertNotEqual(h1, dreidel_hash_v4(data2))

    def test_reverse(self):
        data = list(range(1, 17))
        self.assertNotEqual(dreidel_hash_v4(data), dreidel_hash_v4(data[::-1]))

    def test_permutations(self):
        data = [3, 1, 5, 2, 7, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        random.seed(99)
        perms = [data.copy()]
        for _ in range(19):
            p = data.copy()
            random.shuffle(p)
            perms.append(p)
        hashes = set(dreidel_hash_v4(p) for p in perms)
        self.assertEqual(len(hashes), len(perms))


class TestAvalanche(unittest.TestCase):
    def test_average(self):
        random.seed(999)
        flip_counts = []
        for _ in range(500):
            data = [random.randint(0, 2**16) for _ in range(16)]
            h1 = dreidel_hash_v4(data)
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)
            h2 = dreidel_hash_v4(data2)
            diff = bin(h1 ^ h2).count("1")
            flip_counts.append(diff)

        avg = sum(flip_counts) / len(flip_counts)
        avg_rate = avg / HASH_BITS
        mn = min(flip_counts)
        print(f"\n  v4 avalanche: avg={avg_rate:.3f} ({avg:.1f}/{HASH_BITS} bits), min={mn}")
        self.assertGreater(avg_rate, 0.25)
        self.assertGreater(mn, 0)

    def test_single_bit_flip(self):
        random.seed(42)
        flip_counts = []
        for _ in range(200):
            data = bytes(random.randint(0, 255) for _ in range(64))
            h1 = dreidel_hash_v4(data)
            ba = bytearray(data)
            byte_idx = random.randint(0, len(ba) - 1)
            bit_idx = random.randint(0, 7)
            ba[byte_idx] ^= (1 << bit_idx)
            h2 = dreidel_hash_v4(bytes(ba))
            diff = bin(h1 ^ h2).count("1")
            flip_counts.append(diff)

        avg_rate = sum(flip_counts) / len(flip_counts) / HASH_BITS
        print(f"\n  v4 bit-level avalanche: avg={avg_rate:.3f}")
        self.assertGreater(avg_rate, 0.25)


class TestEdgeCases(unittest.TestCase):
    def test_empty(self):
        h = dreidel_hash_v4([])
        self.assertIsInstance(h, int)

    def test_single_element(self):
        h = dreidel_hash_v4([42])
        self.assertIsInstance(h, int)
        self.assertGreater(h, 0)

    def test_all_zeros(self):
        h = dreidel_hash_v4([0] * 16)
        self.assertIsInstance(h, int)
        # Should not be zero (IV + round constants prevent collapse)
        self.assertGreater(h, 0)

    def test_large_values(self):
        h = dreidel_hash_v4([2**60, 2**60 + 1])
        self.assertIsInstance(h, int)

    def test_large_input(self):
        h = dreidel_hash_v4(list(range(4096)))
        self.assertIsInstance(h, int)


class TestDegenerate(unittest.TestCase):
    """Tiles that might break the SPN  -- identity, near-zero, etc."""

    def test_identity_tile(self):
        """Tile that reduces to identity mod 251  -- should not fix state."""
        tile = [0] * 16
        for i in range(4):
            tile[i * 4 + i] = 1
        h = dreidel_hash_v4(tile)
        self.assertGreater(h, 0)

    def test_near_zero_tile(self):
        """Tile of very small values."""
        h1 = dreidel_hash_v4([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        h2 = dreidel_hash_v4([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertNotEqual(h1, h2)

    def test_repeated_value(self):
        """All same value  -- matrix has rank 1 before diagonal perturbation."""
        h = dreidel_hash_v4([42] * 16)
        self.assertIsInstance(h, int)
        self.assertGreater(h, 0)


class TestSpeedComparison(unittest.TestCase):
    def test_speed(self):
        random.seed(42)
        data_sets = [[random.randint(0, 2**32) for _ in range(16)]
                     for _ in range(200)]

        t0 = time.perf_counter()
        for d in data_sets: dreidel_hash(d)
        v1_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        for d in data_sets: dreidel_hash_v3(d)
        v3_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        for d in data_sets: dreidel_hash_v4(d)
        v4_time = time.perf_counter() - t0

        print(f"\n  Speed (200 × 16-element hashes):")
        print(f"    v1: {v1_time*1000:.1f} ms")
        print(f"    v3: {v3_time*1000:.1f} ms")
        print(f"    v4: {v4_time*1000:.1f} ms  (8 rounds × 4×4 matmul)")


class TestAllVersionsAvalanche(unittest.TestCase):
    def test_comparison(self):
        random.seed(777)
        rates = {"v1": [], "v3": [], "v4": []}
        for _ in range(300):
            data = [random.randint(0, 2**16) for _ in range(16)]
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)

            rates["v1"].append(bin(dreidel_hash(data) ^ dreidel_hash(data2)).count("1") / HASH_BITS)
            rates["v3"].append(bin(dreidel_hash_v3(data) ^ dreidel_hash_v3(data2)).count("1") / HASH_BITS)
            rates["v4"].append(bin(dreidel_hash_v4(data) ^ dreidel_hash_v4(data2)).count("1") / HASH_BITS)

        print(f"\n  {'':>6} {'Avg':>8} {'Std':>8} {'Min':>8}")
        for name, r in rates.items():
            avg = sum(r) / len(r)
            std = (sum((x - avg)**2 for x in r) / len(r))**0.5
            print(f"  {name:>6} {avg:>8.4f} {std:>8.4f} {min(r):>8.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
