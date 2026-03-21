"""Property tests for the Dreidel Hash."""

import random
import unittest

from dreidel_hash import (
    DEFAULT_K,
    DEFAULT_Q,
    dreidel_hash,
    dreidel_hash_hex,
)

HASH_BITS = DEFAULT_Q.bit_length() * DEFAULT_K  # 128


class TestDeterminism(unittest.TestCase):
    """Same input ➜ same output, always."""

    def test_string(self):
        for s in ["hello", "world", "dreidel", "a" * 1000]:
            self.assertEqual(dreidel_hash(s), dreidel_hash(s))

    def test_bytes(self):
        data = bytes(range(256))
        self.assertEqual(dreidel_hash(data), dreidel_hash(data))

    def test_int_list(self):
        data = list(range(100))
        self.assertEqual(dreidel_hash(data), dreidel_hash(data))

    def test_numpy_tile(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        tile = np.array([[1, 2, 3, 4],
                         [5, 6, 7, 8],
                         [9, 10, 11, 12],
                         [13, 14, 15, 16]])
        self.assertEqual(dreidel_hash(tile), dreidel_hash(tile))


class TestFixedOutputSize(unittest.TestCase):
    """Output must always fit within the expected bit range."""

    def test_output_range(self):
        max_val = (1 << HASH_BITS) - 1
        random.seed(42)
        for _ in range(200):
            data = [random.randint(0, 2**32) for _ in range(16)]
            h = dreidel_hash(data)
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, max_val)

    def test_hex_length(self):
        expected = (DEFAULT_Q.bit_length() * DEFAULT_K + 3) // 4  # 32
        for s in ["hello", "world", "test123", "a" * 500]:
            self.assertEqual(len(dreidel_hash_hex(s)), expected)


class TestCollisionResistance(unittest.TestCase):
    """Different inputs should produce different hashes."""

    def test_random_inputs(self):
        random.seed(123)
        hashes = set()
        for _ in range(1000):
            data = [random.randint(0, 2**32) for _ in range(16)]
            hashes.add(dreidel_hash(data))
        self.assertEqual(len(hashes), 1000, "Collision detected among 1000 random inputs")

    def test_sequential_single_element(self):
        hashes = [dreidel_hash([i]) for i in range(1000)]
        self.assertEqual(len(set(hashes)), 1000, "Collision among sequential single-element inputs")

    def test_near_inputs(self):
        """Inputs differing by ±1 in one element must hash differently."""
        base = list(range(16))
        h_base = dreidel_hash(base)
        for i in range(16):
            modified = base.copy()
            modified[i] += 1
            self.assertNotEqual(dreidel_hash(modified), h_base,
                                f"Collision when incrementing element {i}")


class TestAvalanche(unittest.TestCase):
    """Flipping one element should flip ~50% of output bits (avalanche)."""

    def test_average_avalanche(self):
        random.seed(999)
        flip_counts = []

        for _ in range(500):
            data = [random.randint(0, 2**16) for _ in range(16)]
            h1 = dreidel_hash(data)

            # Change one random element by +1
            idx = random.randint(0, 15)
            data2 = data.copy()
            data2[idx] = (data2[idx] + 1) % (2**16)
            h2 = dreidel_hash(data2)

            diff_bits = bin(h1 ^ h2).count("1")
            flip_counts.append(diff_bits)

        avg_flip = sum(flip_counts) / len(flip_counts)
        avg_rate = avg_flip / HASH_BITS
        min_flip = min(flip_counts)

        print(f"\n  Avalanche: avg rate = {avg_rate:.3f} "
              f"({avg_flip:.1f}/{HASH_BITS} bits), "
              f"min flip = {min_flip} bits")

        # A good hash: avg ≈ 0.50.  We accept ≥ 0.30 for this prototype.
        self.assertGreater(avg_rate, 0.30,
                           f"Average avalanche too low: {avg_rate:.3f}")
        # No near-zero cases (every flip should change *something*)
        self.assertGreater(min_flip, 0,
                           "Found an input pair with zero bit difference")

    def test_single_bit_flip(self):
        """Flip a single bit in a byte-level input."""
        random.seed(42)
        flip_counts = []

        for _ in range(200):
            data = bytes(random.randint(0, 255) for _ in range(64))
            h1 = dreidel_hash(data)

            # Flip one random bit
            ba = bytearray(data)
            byte_idx = random.randint(0, len(ba) - 1)
            bit_idx = random.randint(0, 7)
            ba[byte_idx] ^= (1 << bit_idx)
            h2 = dreidel_hash(bytes(ba))

            diff_bits = bin(h1 ^ h2).count("1")
            flip_counts.append(diff_bits)

        avg_rate = sum(flip_counts) / len(flip_counts) / HASH_BITS
        print(f"\n  Bit-level avalanche: avg rate = {avg_rate:.3f}")
        self.assertGreater(avg_rate, 0.25)


class TestOrderSensitivity(unittest.TestCase):
    """Hash must depend on element ordering."""

    def test_swap_two_elements(self):
        data = list(range(1, 17))
        h1 = dreidel_hash(data)

        data2 = data.copy()
        data2[0], data2[1] = data2[1], data2[0]
        h2 = dreidel_hash(data2)
        self.assertNotEqual(h1, h2)

    def test_reverse(self):
        data = list(range(1, 17))
        self.assertNotEqual(dreidel_hash(data), dreidel_hash(data[::-1]))


class TestEdgeCases(unittest.TestCase):
    """Boundary conditions and degenerate inputs."""

    def test_empty(self):
        self.assertEqual(dreidel_hash([]), 0)
        self.assertEqual(dreidel_hash(b""), 0)
        self.assertEqual(dreidel_hash(""), 0)

    def test_single_element(self):
        h = dreidel_hash([42])
        self.assertIsInstance(h, int)
        self.assertGreater(h, 0)

    def test_all_zeros(self):
        h = dreidel_hash([0] * 16)
        self.assertIsInstance(h, int)

    def test_all_ones(self):
        h = dreidel_hash([1] * 16)
        self.assertIsInstance(h, int)
        self.assertNotEqual(h, dreidel_hash([1] * 15))

    def test_large_values(self):
        h = dreidel_hash([2**60, 2**60 + 1])
        self.assertIsInstance(h, int)
        self.assertGreater(h, 0)

    def test_large_input(self):
        """Hash a 64×64 tile (4096 elements)."""
        data = list(range(4096))
        h = dreidel_hash(data)
        self.assertIsInstance(h, int)


if __name__ == "__main__":
    unittest.main(verbosity=2)
