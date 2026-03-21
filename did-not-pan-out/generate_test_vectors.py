"""Generate binary test vectors for CUDA verification.

Usage:
  python generate_test_vectors.py          # all versions
  python generate_test_vectors.py --v1     # v1 only
  python generate_test_vectors.py --v2     # v2 only
  python generate_test_vectors.py --v3     # v3 only

Format (little-endian):
  Header:  int32 n_vectors, int32 tile_size, int32 k
  Per vector:
    uint64[tile_size]   -- input tile
    uint32[k]           -- expected hash components
"""

import struct
import random
import sys

from dreidel_hash import dreidel_hash, DEFAULT_Q, DEFAULT_K
from dreidel_hash_v2 import dreidel_hash_v2
from dreidel_hash_v3 import dreidel_hash_v3


def generate(hash_fn, out_path, label):
    random.seed(42)
    tile_size = 16
    k = DEFAULT_K
    n_vectors = 100
    bits = DEFAULT_Q.bit_length()

    with open(out_path, "wb") as f:
        f.write(struct.pack("<iii", n_vectors, tile_size, k))
        for _ in range(n_vectors):
            tile = [random.randint(0, (1 << 63) - 1) for _ in range(tile_size)]
            h = hash_fn(tile)
            for x in tile:
                f.write(struct.pack("<Q", x))
            for j in range(k):
                f.write(struct.pack("<I", (h >> (bits * j)) & 0xFFFFFFFF))

    print(f"  {label}: {n_vectors} vectors → {out_path}")


def main():
    args = set(sys.argv[1:])
    do_all = len(args) == 0

    print("Generating test vectors...")

    if do_all or "--v1" in args:
        generate(dreidel_hash, "cuda/test_vectors.bin", "v1")

    if do_all or "--v2" in args:
        generate(dreidel_hash_v2, "cuda/test_vectors_v2.bin", "v2")

    if do_all or "--v3" in args:
        generate(dreidel_hash_v3, "cuda/test_vectors_v3.bin", "v3")

    print("Done.")


if __name__ == "__main__":
    main()
