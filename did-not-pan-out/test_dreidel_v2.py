"""Property tests for Dreidel Hash v2 + comparison with v1."""

import random
import unittest

from dreidel_hash_v2 import (
    DEFAULT_K,
    DEFAULT_Q,
    dreidel_hash_v2,
    dreidel_hash_v2_hex,
)
from dreidel_hash import dreidel_hash

HASH_BITS = DEFAULT_Q.bit_length() * DEFAULT_K  # 128


class TestDeterminism(unittest.TestCase):

    def test_string(self):
        for s in ["hello", "world", "dreidel", "a" * 1000]:
            self.assertEqual(dreidel_hash_v2(s), dreidel_hash_v2(s))

    def test_bytes(self):
        data = bytes(range(256))
        self.assertEqual(dreidel_hash_v2(data), dreidel_hash_v2(data))

    def test_int_list(self):
        data = list(range(100))
        self.assertEqual(dreidel_hash_v2(data), dreidel_hash_v2(data))


class TestFixedOutputSize(unittest.TestCase):

    def test_output_range(self):
        max_val = (1 << HASH_BITS) - 1
        random.seed(42)
        for _ in range(200):
            data = [random.randint(0, 2**32) for _ in range(16)]
            h = dreidel_hash_v2(data)
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, max_val)

    def test_hex_length(self):
        expected = (DEFAULT_Q.bit_length() * DEFAULT_K + 3) // 4
        for s in ["hello", "world", "test123", "a" * 500]:
            self.assertEqual(len(dreidel_hash_v2_hex(s)), expected)


class TestCollisionResistance(unittest.TestCase):

    def test_random_inputs(self):
        random.seed(123)
        hashes = set()
        for _ in range(1000):
            data = [random.randint(0, 2**32) for _ in range(16)]
            hashes.add(dreidel_hash_v2(data))
        self.assertEqual(len(hashes), 1000)

    def test_sequential(self):
        hashes = [dreidel_hash_v2([i]) for i in range(1000)]
        self.assertEqual(len(set(hashes)), 1000)

    def test_near_inputs(self):
        base = list(range(16))
        h_base = dreidel_hash_v2(base)
        for i in range(16):
            modified = base.copy()
            modified[i] += 1
            self.assertNotEqual(dreidel_hash_v2(modified), h_base)


class TestCommutativityBroken(unittest.TestCase):
    """v2's key improvement: order must matter due to damped oscillator."""

    def test_swap(self):
        data = list(range(1, 17))
        h1 = dreidel_hash_v2(data)
        data2 = data.copy()
        data2[0], data2[1] = data2[1], data2[0]
        self.assertNotEqual(h1, dreidel_hash_v2(data2))

    def test_reverse(self):
        data = list(range(1, 17))
        self.assertNotEqual(dreidel_hash_v2(data), dreidel_hash_v2(data[::-1]))

    def test_multiple_permutations(self):
        """Several permutations of the same multiset must all differ."""
        data = [3, 1, 5, 2, 7, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        hashes = set()
        import itertools
        # Test 20 random permutations
        random.seed(99)
        perms = [data.copy()]
        for _ in range(19):
            p = data.copy()
            random.shuffle(p)
            perms.append(p)
        for p in perms:
            hashes.add(dreidel_hash_v2(p))
        self.assertEqual(len(hashes), len(perms),
                         "Some permutations collided  -- commutativity not fully broken")


class TestAvalanche(unittest.TestCase):

    def test_average_avalanche(self):
        random.seed(999)
        flip_counts = []
        for _ in range(500):
            data = [random.randint(0, 2**16) for _ in range(16)]
            h1 = dreidel_hash_v2(data)
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)
            h2 = dreidel_hash_v2(data2)
            diff_bits = bin(h1 ^ h2).count("1")
            flip_counts.append(diff_bits)

        avg_flip = sum(flip_counts) / len(flip_counts)
        avg_rate = avg_flip / HASH_BITS
        min_flip = min(flip_counts)
        print(f"\n  v2 avalanche: avg={avg_rate:.3f} "
              f"({avg_flip:.1f}/{HASH_BITS} bits), min={min_flip}")
        self.assertGreater(avg_rate, 0.30)
        self.assertGreater(min_flip, 0)

    def test_single_bit_flip(self):
        random.seed(42)
        flip_counts = []
        for _ in range(200):
            data = bytes(random.randint(0, 255) for _ in range(64))
            h1 = dreidel_hash_v2(data)
            ba = bytearray(data)
            byte_idx = random.randint(0, len(ba) - 1)
            bit_idx = random.randint(0, 7)
            ba[byte_idx] ^= (1 << bit_idx)
            h2 = dreidel_hash_v2(bytes(ba))
            diff_bits = bin(h1 ^ h2).count("1")
            flip_counts.append(diff_bits)

        avg_rate = sum(flip_counts) / len(flip_counts) / HASH_BITS
        print(f"\n  v2 bit-level avalanche: avg={avg_rate:.3f}")
        self.assertGreater(avg_rate, 0.25)


class TestEdgeCases(unittest.TestCase):

    def test_empty(self):
        self.assertEqual(dreidel_hash_v2([]), 0)
        self.assertEqual(dreidel_hash_v2(b""), 0)
        self.assertEqual(dreidel_hash_v2(""), 0)

    def test_single_element(self):
        h = dreidel_hash_v2([42])
        self.assertIsInstance(h, int)
        self.assertGreater(h, 0)

    def test_all_zeros(self):
        h = dreidel_hash_v2([0] * 16)
        self.assertIsInstance(h, int)

    def test_large_values(self):
        h = dreidel_hash_v2([2**60, 2**60 + 1])
        self.assertIsInstance(h, int)
        self.assertGreater(h, 0)

    def test_large_input(self):
        data = list(range(4096))
        h = dreidel_hash_v2(data)
        self.assertIsInstance(h, int)


class TestVelocityDivergence(unittest.TestCase):
    """Show that the hidden velocity state diverges for neighboring inputs."""

    def test_velocity_divergence(self):
        """Two inputs differing by 1 in one element should produce
        rapidly diverging velocity sequences."""
        p = (1 << 61) - 1
        data1 = list(range(16))
        data2 = list(range(16))
        data2[0] = 1  # change element 0 from 0 to 1

        def get_velocities(data):
            position = data[0] % p or 1
            velocity = 1
            vels = []
            for t, x in enumerate(data):
                decel = pow(position, p - 2, p)
                velocity = (velocity - decel) % p
                position = (position + velocity + x + t) % p
                vels.append(velocity)
            return vels

        v1 = get_velocities(data1)
        v2 = get_velocities(data2)

        # After a few steps, velocities should be completely different
        diffs = [abs(a - b) for a, b in zip(v1, v2)]
        # Last velocity should differ by a large amount (not zero, not tiny)
        self.assertGreater(diffs[-1], p // 1000,
                           "Velocity didn't diverge enough")
        print(f"\n  Velocity divergence (last step): {diffs[-1]:.2e} "
              f"(p = {p:.2e})")


class TestV1vsV2Avalanche(unittest.TestCase):
    """Compare avalanche quality between v1 and v2."""

    def test_comparison(self):
        random.seed(777)
        v1_rates = []
        v2_rates = []
        for _ in range(300):
            data = [random.randint(0, 2**16) for _ in range(16)]
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)

            h1_v1 = dreidel_hash(data)
            h2_v1 = dreidel_hash(data2)
            v1_rates.append(bin(h1_v1 ^ h2_v1).count("1") / HASH_BITS)

            h1_v2 = dreidel_hash_v2(data)
            h2_v2 = dreidel_hash_v2(data2)
            v2_rates.append(bin(h1_v2 ^ h2_v2).count("1") / HASH_BITS)

        v1_avg = sum(v1_rates) / len(v1_rates)
        v2_avg = sum(v2_rates) / len(v2_rates)
        v1_min = min(v1_rates)
        v2_min = min(v2_rates)
        v1_std = (sum((r - v1_avg)**2 for r in v1_rates) / len(v1_rates))**0.5
        v2_std = (sum((r - v2_avg)**2 for r in v2_rates) / len(v2_rates))**0.5

        print(f"\n  {'':>6} {'Avg':>8} {'Std':>8} {'Min':>8}")
        print(f"  {'v1':>6} {v1_avg:>8.4f} {v1_std:>8.4f} {v1_min:>8.4f}")
        print(f"  {'v2':>6} {v2_avg:>8.4f} {v2_std:>8.4f} {v2_min:>8.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
