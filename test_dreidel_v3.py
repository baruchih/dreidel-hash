"""Property tests for Dreidel Hash v3 + comparison with v1 and v2."""

import random
import time
import unittest

from dreidel_hash import dreidel_hash
from dreidel_hash_v2 import dreidel_hash_v2
from dreidel_hash_v3 import (
    DEFAULT_K,
    DEFAULT_Q,
    dreidel_hash_v3,
    dreidel_hash_v3_hex,
)

HASH_BITS = DEFAULT_Q.bit_length() * DEFAULT_K  # 128


class TestDeterminism(unittest.TestCase):

    def test_string(self):
        for s in ["hello", "world", "dreidel", "a" * 1000]:
            self.assertEqual(dreidel_hash_v3(s), dreidel_hash_v3(s))

    def test_bytes(self):
        data = bytes(range(256))
        self.assertEqual(dreidel_hash_v3(data), dreidel_hash_v3(data))

    def test_int_list(self):
        data = list(range(100))
        self.assertEqual(dreidel_hash_v3(data), dreidel_hash_v3(data))


class TestFixedOutputSize(unittest.TestCase):

    def test_output_range(self):
        max_val = (1 << HASH_BITS) - 1
        random.seed(42)
        for _ in range(200):
            data = [random.randint(0, 2**32) for _ in range(16)]
            h = dreidel_hash_v3(data)
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, max_val)

    def test_hex_length(self):
        expected = (DEFAULT_Q.bit_length() * DEFAULT_K + 3) // 4
        for s in ["hello", "world", "test123", "a" * 500]:
            self.assertEqual(len(dreidel_hash_v3_hex(s)), expected)


class TestCollisionResistance(unittest.TestCase):

    def test_random_inputs(self):
        random.seed(123)
        hashes = set()
        for _ in range(1000):
            data = [random.randint(0, 2**32) for _ in range(16)]
            hashes.add(dreidel_hash_v3(data))
        self.assertEqual(len(hashes), 1000)

    def test_sequential(self):
        hashes = [dreidel_hash_v3([i]) for i in range(1000)]
        self.assertEqual(len(set(hashes)), 1000)

    def test_near_inputs(self):
        base = list(range(16))
        h_base = dreidel_hash_v3(base)
        for i in range(16):
            modified = base.copy()
            modified[i] += 1
            self.assertNotEqual(dreidel_hash_v3(modified), h_base)


class TestCommutativityBroken(unittest.TestCase):

    def test_swap(self):
        data = list(range(1, 17))
        h1 = dreidel_hash_v3(data)
        data2 = data.copy()
        data2[0], data2[1] = data2[1], data2[0]
        self.assertNotEqual(h1, dreidel_hash_v3(data2))

    def test_reverse(self):
        data = list(range(1, 17))
        self.assertNotEqual(dreidel_hash_v3(data), dreidel_hash_v3(data[::-1]))

    def test_multiple_permutations(self):
        data = [3, 1, 5, 2, 7, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        random.seed(99)
        perms = [data.copy()]
        for _ in range(19):
            p = data.copy()
            random.shuffle(p)
            perms.append(p)
        hashes = set(dreidel_hash_v3(p) for p in perms)
        self.assertEqual(len(hashes), len(perms))


class TestAvalanche(unittest.TestCase):

    def test_average_avalanche(self):
        random.seed(999)
        flip_counts = []
        for _ in range(500):
            data = [random.randint(0, 2**16) for _ in range(16)]
            h1 = dreidel_hash_v3(data)
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)
            h2 = dreidel_hash_v3(data2)
            diff_bits = bin(h1 ^ h2).count("1")
            flip_counts.append(diff_bits)

        avg_flip = sum(flip_counts) / len(flip_counts)
        avg_rate = avg_flip / HASH_BITS
        min_flip = min(flip_counts)
        print(f"\n  v3 avalanche: avg={avg_rate:.3f} "
              f"({avg_flip:.1f}/{HASH_BITS} bits), min={min_flip}")
        self.assertGreater(avg_rate, 0.30)
        self.assertGreater(min_flip, 0)

    def test_single_bit_flip(self):
        random.seed(42)
        flip_counts = []
        for _ in range(200):
            data = bytes(random.randint(0, 255) for _ in range(64))
            h1 = dreidel_hash_v3(data)
            ba = bytearray(data)
            byte_idx = random.randint(0, len(ba) - 1)
            bit_idx = random.randint(0, 7)
            ba[byte_idx] ^= (1 << bit_idx)
            h2 = dreidel_hash_v3(bytes(ba))
            diff_bits = bin(h1 ^ h2).count("1")
            flip_counts.append(diff_bits)

        avg_rate = sum(flip_counts) / len(flip_counts) / HASH_BITS
        print(f"\n  v3 bit-level avalanche: avg={avg_rate:.3f}")
        self.assertGreater(avg_rate, 0.25)


class TestEdgeCases(unittest.TestCase):

    def test_empty(self):
        self.assertEqual(dreidel_hash_v3([]), 0)
        self.assertEqual(dreidel_hash_v3(b""), 0)
        self.assertEqual(dreidel_hash_v3(""), 0)

    def test_single_element(self):
        h = dreidel_hash_v3([42])
        self.assertIsInstance(h, int)
        self.assertGreater(h, 0)

    def test_all_zeros(self):
        h = dreidel_hash_v3([0] * 16)
        self.assertIsInstance(h, int)

    def test_large_values(self):
        h = dreidel_hash_v3([2**60, 2**60 + 1])
        self.assertIsInstance(h, int)
        self.assertGreater(h, 0)


class TestSpeedComparison(unittest.TestCase):
    """v3 should be significantly faster than v2, close to v1."""

    def test_speed(self):
        random.seed(42)
        data_sets = [[random.randint(0, 2**32) for _ in range(16)]
                     for _ in range(200)]

        # v1
        t0 = time.perf_counter()
        for d in data_sets:
            dreidel_hash(d)
        v1_time = time.perf_counter() - t0

        # v2
        t0 = time.perf_counter()
        for d in data_sets:
            dreidel_hash_v2(d)
        v2_time = time.perf_counter() - t0

        # v3
        t0 = time.perf_counter()
        for d in data_sets:
            dreidel_hash_v3(d)
        v3_time = time.perf_counter() - t0

        print(f"\n  Speed (200 × 16-element hashes):")
        print(f"    v1: {v1_time*1000:.1f} ms  (1.0×)")
        print(f"    v2: {v2_time*1000:.1f} ms  ({v2_time/v1_time:.1f}×)")
        print(f"    v3: {v3_time*1000:.1f} ms  ({v3_time/v1_time:.1f}×)")

        # v3 should be faster than v2
        self.assertLess(v3_time, v2_time, "v3 should be faster than v2")


class TestAllThreeAvalanche(unittest.TestCase):
    """Compare avalanche across all three versions."""

    def test_comparison(self):
        random.seed(777)
        v1_rates, v2_rates, v3_rates = [], [], []
        for _ in range(300):
            data = [random.randint(0, 2**16) for _ in range(16)]
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)

            v1_rates.append(bin(dreidel_hash(data) ^ dreidel_hash(data2)).count("1") / HASH_BITS)
            v2_rates.append(bin(dreidel_hash_v2(data) ^ dreidel_hash_v2(data2)).count("1") / HASH_BITS)
            v3_rates.append(bin(dreidel_hash_v3(data) ^ dreidel_hash_v3(data2)).count("1") / HASH_BITS)

        def stats(rates):
            avg = sum(rates) / len(rates)
            std = (sum((r - avg)**2 for r in rates) / len(rates))**0.5
            return avg, std, min(rates)

        print(f"\n  {'':>6} {'Avg':>8} {'Std':>8} {'Min':>8}")
        for name, rates in [("v1", v1_rates), ("v2", v2_rates), ("v3", v3_rates)]:
            a, s, m = stats(rates)
            print(f"  {name:>6} {a:>8.4f} {s:>8.4f} {m:>8.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
