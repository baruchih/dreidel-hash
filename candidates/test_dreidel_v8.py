"""Property tests for Dreidel Hash v8  -- 4-prime 16×16 Dreidel Ball."""

import random
import time
import unittest

from dreidel_hash_v8 import (
    dreidel_hash_v8, dreidel_hash_v8_hex,
    PRIMES, PRODUCT, HASH_BITS,
)
from dreidel_hash_v5 import dreidel_hash_v5
from dreidel_hash_v7 import dreidel_hash_v7


class TestDeterminism(unittest.TestCase):
    def test_string(self):
        for s in ["hello", "world", "dreidel", "a" * 1000]:
            self.assertEqual(dreidel_hash_v8(s), dreidel_hash_v8(s))

    def test_bytes(self):
        self.assertEqual(dreidel_hash_v8(bytes(range(256))),
                         dreidel_hash_v8(bytes(range(256))))

    def test_int_list(self):
        data = list(range(100))
        self.assertEqual(dreidel_hash_v8(data), dreidel_hash_v8(data))


class TestFixedOutputSize(unittest.TestCase):
    def test_output_range(self):
        max_val = (1 << HASH_BITS) - 1
        random.seed(42)
        for _ in range(200):
            data = [random.randint(0, 2**32) for _ in range(256)]
            h = dreidel_hash_v8(data)
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, max_val)

    def test_hex_length(self):
        for s in ["hello", "world", "test123"]:
            self.assertEqual(len(dreidel_hash_v8_hex(s)), 32)


class TestCollisionResistance(unittest.TestCase):
    def test_random_inputs(self):
        random.seed(123)
        hashes = set()
        for _ in range(1000):
            data = [random.randint(0, 2**32) for _ in range(256)]
            hashes.add(dreidel_hash_v8(data))
        self.assertEqual(len(hashes), 1000)

    def test_sequential(self):
        hashes = [dreidel_hash_v8([i]) for i in range(500)]
        self.assertEqual(len(set(hashes)), 500)

    def test_aliasing_improved(self):
        """v5 aliases at 251, v7 at 60491, v8 should not alias at either."""
        h0 = dreidel_hash_v8([0])
        h251 = dreidel_hash_v8([251])
        h60491 = dreidel_hash_v8([60491])
        self.assertNotEqual(h0, h251, "v8 should not alias at 251")
        self.assertNotEqual(h0, h60491, "v8 should not alias at 60491")

    def test_aliasing_at_product(self):
        """v8 DOES alias at PRODUCT = 3,365,952,247."""
        h0 = dreidel_hash_v8([0])
        h_prod = dreidel_hash_v8([PRODUCT])
        self.assertEqual(h0, h_prod,
                         f"v8 should alias at PRODUCT={PRODUCT}")

    def test_near_inputs(self):
        base = list(range(256))
        h_base = dreidel_hash_v8(base)
        for i in range(0, 256, 32):
            mod = base.copy()
            mod[i] += 1
            self.assertNotEqual(dreidel_hash_v8(mod), h_base)


class TestCommutativity(unittest.TestCase):
    def test_swap(self):
        data = list(range(1, 257))
        h1 = dreidel_hash_v8(data)
        data2 = data.copy()
        data2[0], data2[1] = data2[1], data2[0]
        self.assertNotEqual(h1, dreidel_hash_v8(data2))

    def test_reverse(self):
        data = list(range(1, 257))
        self.assertNotEqual(dreidel_hash_v8(data), dreidel_hash_v8(data[::-1]))


class TestAvalanche(unittest.TestCase):
    def test_average(self):
        random.seed(999)
        flips = []
        for _ in range(200):
            data = [random.randint(0, 250) for _ in range(256)]
            h1 = dreidel_hash_v8(data)
            idx = random.randint(0, 255)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % 251
            h2 = dreidel_hash_v8(data2)
            flips.append(bin(h1 ^ h2).count("1"))

        avg = sum(flips) / len(flips)
        rate = avg / HASH_BITS
        print(f"\n  v8 avalanche: avg={rate:.3f} ({avg:.1f}/{HASH_BITS} bits), min={min(flips)}")
        self.assertGreater(rate, 0.25)
        self.assertGreater(min(flips), 0)


class TestEdgeCases(unittest.TestCase):
    def test_empty(self):
        h = dreidel_hash_v8([])
        self.assertIsInstance(h, int)

    def test_single(self):
        self.assertGreater(dreidel_hash_v8([42]), 0)

    def test_all_zeros(self):
        self.assertGreater(dreidel_hash_v8([0] * 256), 0)


class TestVersionComparison(unittest.TestCase):
    def test_aliasing_progression(self):
        """Show aliasing distance improvement across versions."""
        print("\n  Aliasing progression:")
        pairs = [(0, 251), (0, 60491), (0, PRODUCT)]
        labels = ["dist 251", "dist 60491", f"dist {PRODUCT}"]

        for (a, b), label in zip(pairs, labels):
            v5_match = dreidel_hash_v5([a]) == dreidel_hash_v5([b])
            v7_match = dreidel_hash_v7([a]) == dreidel_hash_v7([b])
            v8_match = dreidel_hash_v8([a]) == dreidel_hash_v8([b])
            print(f"    {label:>20}: v5={'Y' if v5_match else 'N'}  "
                  f"v7={'Y' if v7_match else 'N'}  "
                  f"v8={'Y' if v8_match else 'N'}")

    def test_speed(self):
        random.seed(42)
        data_sets = [[random.randint(0, 250) for _ in range(256)]
                     for _ in range(20)]

        t0 = time.perf_counter()
        for d in data_sets: dreidel_hash_v7(d)
        v7_t = time.perf_counter() - t0

        t0 = time.perf_counter()
        for d in data_sets: dreidel_hash_v8(d)
        v8_t = time.perf_counter() - t0

        print(f"\n  Speed (20 × 16×16 hashes):")
        print(f"    v7 (2 primes): {v7_t*1000:.1f} ms")
        print(f"    v8 (4 primes): {v8_t*1000:.1f} ms  ({v8_t/v7_t:.1f}×)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
