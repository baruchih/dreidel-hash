"""Property tests for Dreidel Hash v6  -- dual-prime 4D Dreidel Ball."""

import random
import time
import unittest

from dreidel_hash_v6 import (
    dreidel_hash_v6, dreidel_hash_v6_hex,
    PRIMES, PRODUCT, HASH_BITS,
)
from dreidel_hash_v5 import dreidel_hash_v5


class TestDeterminism(unittest.TestCase):
    def test_string(self):
        for s in ["hello", "world", "dreidel", "a" * 1000]:
            self.assertEqual(dreidel_hash_v6(s), dreidel_hash_v6(s))

    def test_bytes(self):
        self.assertEqual(dreidel_hash_v6(bytes(range(256))),
                         dreidel_hash_v6(bytes(range(256))))

    def test_int_list(self):
        data = list(range(100))
        self.assertEqual(dreidel_hash_v6(data), dreidel_hash_v6(data))


class TestFixedOutputSize(unittest.TestCase):
    def test_output_range(self):
        max_val = (1 << HASH_BITS) - 1
        random.seed(42)
        for _ in range(200):
            data = [random.randint(0, 2**32) for _ in range(16)]
            h = dreidel_hash_v6(data)
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, max_val)

    def test_hex_length(self):
        for s in ["hello", "world", "test123"]:
            self.assertEqual(len(dreidel_hash_v6_hex(s)), 32)


class TestCollisionResistance(unittest.TestCase):
    def test_random_inputs(self):
        random.seed(123)
        hashes = set()
        for _ in range(1000):
            data = [random.randint(0, 2**32) for _ in range(16)]
            hashes.add(dreidel_hash_v6(data))
        self.assertEqual(len(hashes), 1000)

    def test_sequential_in_field(self):
        """Values 0..250 must be unique  -- v6 uses two primes so
        aliasing requires matching BOTH mod 251 AND mod 241."""
        hashes = [dreidel_hash_v6([i]) for i in range(500)]
        self.assertEqual(len(set(hashes)), 500,
                         "Collisions within 500 sequential inputs")

    def test_aliasing_distance(self):
        """Inputs that differ by 251 should NOT collide in v6
        (they collide in v5 but not v6 since 251 ≢ 0 mod 241)."""
        h0 = dreidel_hash_v6([0])
        h251 = dreidel_hash_v6([251])
        self.assertNotEqual(h0, h251,
                            "v6 should not alias at distance 251")

    def test_near_inputs(self):
        base = list(range(16))
        h_base = dreidel_hash_v6(base)
        for i in range(16):
            mod = base.copy()
            mod[i] += 1
            self.assertNotEqual(dreidel_hash_v6(mod), h_base)


class TestCommutativity(unittest.TestCase):
    def test_swap(self):
        data = list(range(1, 17))
        h1 = dreidel_hash_v6(data)
        data2 = data.copy()
        data2[0], data2[1] = data2[1], data2[0]
        self.assertNotEqual(h1, dreidel_hash_v6(data2))

    def test_reverse(self):
        data = list(range(1, 17))
        self.assertNotEqual(dreidel_hash_v6(data), dreidel_hash_v6(data[::-1]))

    def test_permutations(self):
        data = [3, 1, 5, 2, 7, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        random.seed(99)
        perms = [data.copy()]
        for _ in range(19):
            p = data.copy()
            random.shuffle(p)
            perms.append(p)
        hashes = set(dreidel_hash_v6(p) for p in perms)
        self.assertEqual(len(hashes), len(perms))


class TestAvalanche(unittest.TestCase):
    def test_average(self):
        random.seed(999)
        flips = []
        for _ in range(500):
            data = [random.randint(0, 2**16) for _ in range(16)]
            h1 = dreidel_hash_v6(data)
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)
            h2 = dreidel_hash_v6(data2)
            flips.append(bin(h1 ^ h2).count("1"))

        avg = sum(flips) / len(flips)
        rate = avg / HASH_BITS
        print(f"\n  v6 avalanche: avg={rate:.3f} ({avg:.1f}/{HASH_BITS} bits), min={min(flips)}")
        self.assertGreater(rate, 0.30)
        self.assertGreater(min(flips), 0)

    def test_single_bit(self):
        random.seed(42)
        flips = []
        for _ in range(200):
            data = bytes(random.randint(0, 255) for _ in range(64))
            h1 = dreidel_hash_v6(data)
            ba = bytearray(data)
            bi = random.randint(0, len(ba) - 1)
            ba[bi] ^= (1 << random.randint(0, 7))
            h2 = dreidel_hash_v6(bytes(ba))
            flips.append(bin(h1 ^ h2).count("1"))
        rate = sum(flips) / len(flips) / HASH_BITS
        print(f"\n  v6 bit-level avalanche: avg={rate:.3f}")
        self.assertGreater(rate, 0.25)


class TestEdgeCases(unittest.TestCase):
    def test_empty(self):
        h = dreidel_hash_v6([])
        self.assertIsInstance(h, int)

    def test_single(self):
        self.assertGreater(dreidel_hash_v6([42]), 0)

    def test_all_zeros(self):
        self.assertGreater(dreidel_hash_v6([0] * 16), 0)

    def test_large_input(self):
        h = dreidel_hash_v6(list(range(4096)))
        self.assertIsInstance(h, int)


class TestV5vsV6(unittest.TestCase):
    """v6 should fix v5's aliasing while matching avalanche quality."""

    def test_v5_aliases_v6_doesnt(self):
        """v5: hash([0]) == hash([251]). v6: they differ."""
        v5_0 = dreidel_hash_v5([0])
        v5_251 = dreidel_hash_v5([251])
        self.assertEqual(v5_0, v5_251, "v5 should alias at 251")

        v6_0 = dreidel_hash_v6([0])
        v6_251 = dreidel_hash_v6([251])
        self.assertNotEqual(v6_0, v6_251, "v6 should NOT alias at 251")

    def test_avalanche_comparison(self):
        random.seed(777)
        v5_r, v6_r = [], []
        for _ in range(300):
            data = [random.randint(0, 2**16) for _ in range(16)]
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)
            v5_r.append(bin(dreidel_hash_v5(data) ^ dreidel_hash_v5(data2)).count("1") / HASH_BITS)
            v6_r.append(bin(dreidel_hash_v6(data) ^ dreidel_hash_v6(data2)).count("1") / HASH_BITS)

        def s(r):
            a = sum(r)/len(r)
            return a, (sum((x-a)**2 for x in r)/len(r))**.5, min(r)

        print(f"\n  {'':>6} {'Avg':>8} {'Std':>8} {'Min':>8}")
        for name, r in [("v5", v5_r), ("v6", v6_r)]:
            a, sd, m = s(r)
            print(f"  {name:>6} {a:>8.4f} {sd:>8.4f} {m:>8.4f}")

    def test_speed_comparison(self):
        random.seed(42)
        data_sets = [[random.randint(0, 2**32) for _ in range(16)]
                     for _ in range(100)]

        t0 = time.perf_counter()
        for d in data_sets:
            dreidel_hash_v5(d)
        v5_t = time.perf_counter() - t0

        t0 = time.perf_counter()
        for d in data_sets:
            dreidel_hash_v6(d)
        v6_t = time.perf_counter() - t0

        print(f"\n  Speed (100 hashes):")
        print(f"    v5: {v5_t*1000:.1f} ms")
        print(f"    v6: {v6_t*1000:.1f} ms  ({v6_t/v5_t:.1f}× v5)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
