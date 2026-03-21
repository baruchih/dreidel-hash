"""Property tests for Dreidel Hash v7  -- 16×16 dual-prime Dreidel Ball."""

import random
import time
import unittest

from dreidel_hash_v7 import dreidel_hash_v7, dreidel_hash_v7_hex, PRIMES, HASH_BITS
from dreidel_hash_v5 import dreidel_hash_v5
from dreidel_hash_v6 import dreidel_hash_v6


class TestDeterminism(unittest.TestCase):
    def test_string(self):
        for s in ["hello", "world", "dreidel", "a" * 1000]:
            self.assertEqual(dreidel_hash_v7(s), dreidel_hash_v7(s))

    def test_bytes(self):
        self.assertEqual(dreidel_hash_v7(bytes(range(256))),
                         dreidel_hash_v7(bytes(range(256))))

    def test_int_list(self):
        data = list(range(100))
        self.assertEqual(dreidel_hash_v7(data), dreidel_hash_v7(data))


class TestFixedOutputSize(unittest.TestCase):
    def test_output_range(self):
        max_val = (1 << HASH_BITS) - 1
        random.seed(42)
        for _ in range(200):
            data = [random.randint(0, 2**32) for _ in range(256)]
            h = dreidel_hash_v7(data)
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, max_val)

    def test_hex_length(self):
        for s in ["hello", "world", "test123"]:
            self.assertEqual(len(dreidel_hash_v7_hex(s)), 32)


class TestCollisionResistance(unittest.TestCase):
    def test_random_inputs(self):
        random.seed(123)
        hashes = set()
        for _ in range(1000):
            data = [random.randint(0, 2**32) for _ in range(256)]
            hashes.add(dreidel_hash_v7(data))
        self.assertEqual(len(hashes), 1000)

    def test_sequential(self):
        hashes = [dreidel_hash_v7([i]) for i in range(500)]
        self.assertEqual(len(set(hashes)), 500)

    def test_aliasing_fixed(self):
        """v5 aliases at 251, v7 (like v6) should not."""
        h0 = dreidel_hash_v7([0])
        h251 = dreidel_hash_v7([251])
        self.assertNotEqual(h0, h251)

    def test_near_inputs(self):
        base = list(range(256))
        h_base = dreidel_hash_v7(base)
        for i in range(0, 256, 16):
            mod = base.copy()
            mod[i] += 1
            self.assertNotEqual(dreidel_hash_v7(mod), h_base)


class TestCommutativity(unittest.TestCase):
    def test_swap(self):
        data = list(range(1, 257))
        h1 = dreidel_hash_v7(data)
        data2 = data.copy()
        data2[0], data2[1] = data2[1], data2[0]
        self.assertNotEqual(h1, dreidel_hash_v7(data2))

    def test_reverse(self):
        data = list(range(1, 257))
        self.assertNotEqual(dreidel_hash_v7(data), dreidel_hash_v7(data[::-1]))

    def test_permutations(self):
        data = list(range(1, 257))
        random.seed(99)
        perms = [data.copy()]
        for _ in range(19):
            p = data.copy()
            random.shuffle(p)
            perms.append(p)
        hashes = set(dreidel_hash_v7(p) for p in perms)
        self.assertEqual(len(hashes), len(perms))


class TestAvalanche(unittest.TestCase):
    def test_average(self):
        random.seed(999)
        flips = []
        for _ in range(300):
            data = [random.randint(0, 250) for _ in range(256)]
            h1 = dreidel_hash_v7(data)
            idx = random.randint(0, 255)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % 251
            h2 = dreidel_hash_v7(data2)
            flips.append(bin(h1 ^ h2).count("1"))

        avg = sum(flips) / len(flips)
        rate = avg / HASH_BITS
        print(f"\n  v7 avalanche: avg={rate:.3f} ({avg:.1f}/{HASH_BITS} bits), min={min(flips)}")
        self.assertGreater(rate, 0.25)
        self.assertGreater(min(flips), 0)


class TestEdgeCases(unittest.TestCase):
    def test_empty(self):
        h = dreidel_hash_v7([])
        self.assertIsInstance(h, int)

    def test_single(self):
        self.assertGreater(dreidel_hash_v7([42]), 0)

    def test_all_zeros(self):
        self.assertGreater(dreidel_hash_v7([0] * 256), 0)

    def test_large_input(self):
        h = dreidel_hash_v7(list(range(4096)))
        self.assertIsInstance(h, int)


class TestDegenerate(unittest.TestCase):
    def test_zero_tile(self):
        h1 = dreidel_hash_v7([0] * 256)
        h2 = dreidel_hash_v7([1] + [0] * 255)
        self.assertNotEqual(h1, h2)

    def test_identity_tile(self):
        tile = [0] * 256
        for i in range(16):
            tile[i * 16 + i] = 1
        h = dreidel_hash_v7(tile)
        self.assertGreater(h, 0)


class TestRoundSensitivity(unittest.TestCase):
    def test_rounds(self):
        """Avalanche should be good even at low round counts for 16×16."""
        random.seed(42)
        print("\n  Round sensitivity (16×16):")
        print(f"  {'Rounds':>6} | {'Avg':>6}")
        print(f"  {'-'*6}-+-{'-'*6}")
        for R in [1, 2, 3, 4]:
            flips = []
            for _ in range(100):
                data = [random.randint(0, 250) for _ in range(256)]
                h1 = dreidel_hash_v7(data, rounds=R)
                idx = random.randint(0, 255)
                data2 = data.copy()
                data2[idx] = (data2[idx] + 1) % 251
                h2 = dreidel_hash_v7(data2, rounds=R)
                flips.append(bin(h1 ^ h2).count("1") / HASH_BITS)
            avg = sum(flips) / len(flips)
            print(f"  {R:>6} | {avg:.4f}")


class TestSpeedComparison(unittest.TestCase):
    def test_speed(self):
        random.seed(42)
        data_16 = [[random.randint(0, 250) for _ in range(16)] for _ in range(50)]
        data_256 = [[random.randint(0, 250) for _ in range(256)] for _ in range(50)]

        t0 = time.perf_counter()
        for d in data_16: dreidel_hash_v5(d)
        v5_t = time.perf_counter() - t0

        t0 = time.perf_counter()
        for d in data_16: dreidel_hash_v6(d)
        v6_t = time.perf_counter() - t0

        t0 = time.perf_counter()
        for d in data_256: dreidel_hash_v7(d)
        v7_t = time.perf_counter() - t0

        print(f"\n  Speed (50 hashes):")
        print(f"    v5 (4×4, 1 prime):   {v5_t*1000:.1f} ms")
        print(f"    v6 (4×4, 2 primes):  {v6_t*1000:.1f} ms")
        print(f"    v7 (16×16, 2 primes): {v7_t*1000:.1f} ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
