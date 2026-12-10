# Version Comparison

> **⚠️ Status: broken. Do not use.** v3 has a hand-constructible collision and second-preimage attack, v11 has a trivial padding collision, and v8 has not been seriously attacked. None of these is a usable hash function. The numbers below are real measurements, but they did not measure security. Details are at the top of the [README](README.md).

GPU execution tiers:
- **CPU**: bitwise ops, forces gear switch from GEMM hardware (Blake3)
- **CUDA**: multiply-add in GF(p), stays on GPU compute cores, no gear switch
- **TensorCore**: INT8 matrix multiply, dedicated tensor hardware (wmma) -- designed but not yet benchmarked on TC hardware

| Ver | Avalanche | Weak cells | Collisions | Degree | Field | Tiles/sec (T4) | Architecture | GPU | Status |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.499 | 0/16K | 0/50K | **16** | GF(2^61) | 164M | Multiplicative chain | CUDA | Superseded (degree) |
| v2 | 0.499 | 0/16K | 0/50K | ~2^976 | GF(2^61) | 60M | Modular inverse | CUDA | Superseded (speed) |
| **v3** | **0.500** | 0/16K | 0/50K | **65,536** | GF(2^61) | **481M** | Squaring oscillator | CUDA | **Broken** (collision constructed) |
| v4 | 0.498 | 0/16K | 0/50K | 256 | GF(251) | -- | Element-wise SPN | CUDA | Abandoned (not dreidel) |
| v5 | 0.499 | 0/16K | 0/50K | **256** | GF(251) | 1,192M | 4D ball, matrix sq | TC (untested) | Fast, weak degree |
| v6 | 0.500 | 0/16K | 0/50K | **256** | GF(60K) | 568M | Dual-prime CRT | TC (untested) | v5 + aliasing fix |
| v7 | 0.498 | 0/16K | 0/50K | **256** | GF(60K) | 11M* | 16x16 ball | TC (untested) | v6 at TC size |
| **v8** | 0.504 | 0/16K | 0/50K | **256** | GF(3.4B) | 2.6M* | 4-prime CRT | TC (untested) | No known break, not seriously attacked |
| v9 | 0.500 | 0/16K | 0/50K | ~123M | GF(251) | -- | Collider + magnet | CUDA | Experimental |
| v10 | **0.373** | **6K/16K** | 0/10K | -- | GF(2^61) | -- | Vector oscillator | CUDA | **Failed** |
| **v11** | **0.502** | 0/16K | 0/500K | **~131K** | GF(2^61) | **406M** | Circulant Hamiltonian | CUDA | **Broken** (padding collision) |

*T4 scalar -- TensorCore execution not benchmarked

Degree values in **bold** indicate potential concern: 16 is well below the Groebner basis practical limit (~1000), 256 is near it. Values above 1000 suggest resistance based on current solver capabilities, but algebraic degree alone is not a security proof. No formal proof of security exists for any version.

## The Three Candidates

| | v3 | v8 | v11 |
|---|---|---|---|
| **Tiles/sec (T4)** | 481M | 2.6M* | 406M |
| **GB/sec** | 62 | --* | 52 |
| **Time/tile** | 2.1 ns | 384 ns* | 2.5 ns |
| **Avalanche** | 0.500 | 0.504 | 0.502 |
| **Algebraic degree** | 65,536 | 256 | ~131K (16x16) |
| **Field** | GF(2^61) | GF(3.4B) CRT | GF(2^61) |
| **Aliasing** | None | dist 3.4B | None |
| **Designed target** | CUDA | TensorCore (untested) | CUDA |
| **Structure** | Two-field oscillator | Poseidon-adjacent | Circulant Hamiltonian |

*v8 on T4 runs on scalar CUDA cores. 16x16 INT8 wmma needs A100 -- not yet benchmarked.

For context: Blake3 achieves an estimated ~5-10M tiles/sec on A100 and ~2-5 GB/sec based on reported GPU Blake3 benchmarks. These are cross-hardware estimates, not our measurements.
