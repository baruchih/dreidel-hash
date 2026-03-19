"""Generate binary test vectors for CUDA verification.

Run this on any machine with Python, then copy test_vectors.bin
to the CUDA build directory for ./dreidel_hash --verify.

Format (little-endian):
  Header:  int32 n_vectors, int32 tile_size, int32 k
  Per vector:
    uint64[tile_size]  — input tile
    uint32[k]          — expected hash components
"""

import struct
import random
from dreidel_hash import dreidel_hash, DEFAULT_Q, DEFAULT_K


def main():
    random.seed(42)

    tile_size  = 16         # 4×4 tile
    k          = DEFAULT_K  # 4 evaluation points
    n_vectors  = 100
    bits       = DEFAULT_Q.bit_length()  # 32

    out_path = "cuda/test_vectors.bin"

    with open(out_path, "wb") as f:
        # Header
        f.write(struct.pack("<iii", n_vectors, tile_size, k))

        for v in range(n_vectors):
            # Random tile (uint64 values)
            tile = [random.randint(0, (1 << 63) - 1) for _ in range(tile_size)]
            h = dreidel_hash(tile)

            # Write tile
            for x in tile:
                f.write(struct.pack("<Q", x))

            # Write hash components (k × uint32)
            for j in range(k):
                val = (h >> (bits * j)) & 0xFFFFFFFF
                f.write(struct.pack("<I", val))

    print(f"Generated {n_vectors} test vectors → {out_path}")
    print(f"  tile_size={tile_size}  k={k}  ({k * bits}-bit hashes)")

    # Print first few for manual spot-checking
    random.seed(42)
    print("\nFirst 3 vectors (hex):")
    for i in range(3):
        tile = [random.randint(0, (1 << 63) - 1) for _ in range(tile_size)]
        from dreidel_hash import dreidel_hash_hex
        h = dreidel_hash_hex(tile)
        print(f"  [{i}] {h}")


if __name__ == "__main__":
    main()
