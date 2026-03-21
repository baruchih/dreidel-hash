# Version Comparison

GPU execution tiers:
- **CPU**: bitwise ops, forces gear switch from GEMM hardware (Blake3)
- **CUDA**: multiply-add in GF(p), stays on GPU compute cores, no gear switch
- **TensorCore**: INT8 matrix multiply, dedicated tensor hardware (wmma)

| Ver | Avalanche | Weak cells | Collisions | Degree | Field | Tiles/sec (T4) | Architecture | GPU | Status |
|---|---|---|---|---|---|---|---|---|---|
| Blake3 | ~0.50 | 0 | 0 | N/A | bits | ~5-10M (A100) | Bitwise rounds | CPU | Baseline |
| v1 | 0.499 | 0/16K | 0/50K | **16** | GF(2^61) | 164M | Multiplicative chain | CUDA | Superseded (degree) |
| v2 | 0.499 | 0/16K | 0/50K | ~2^976 | GF(2^61) | 60M | Modular inverse | CUDA | Superseded (speed) |
| **v3** | **0.500** | 0/16K | 0/50K | **65,536** | GF(2^61) | **481M** | Squaring oscillator | CUDA | **Candidate** |
| v4 | 0.498 | 0/16K | 0/50K | 256 | GF(251) | -- | Element-wise SPN | CUDA | Abandoned (not dreidel) |
| v5 | 0.499 | 0/16K | 0/50K | **256** | GF(251) | 1,192M | 4D ball, matrix sq | TensorCore | Fast, weak degree |
| v6 | 0.500 | 0/16K | 0/50K | **256** | GF(60K) | 568M | Dual-prime CRT | TensorCore | v5 + aliasing fix |
| v7 | 0.498 | 0/16K | 0/50K | **256** | GF(60K) | 11M* | 16x16 ball | TensorCore | v6 at TC size |
| **v8** | 0.504 | 0/16K | 0/50K | **256** | GF(3.4B) | 2.6M* | 4-prime CRT | TensorCore | **Candidate** |
| v9 | 0.500 | 0/16K | 0/50K | ~123M | GF(251) | -- | Collider + magnet | CUDA | Experimental |
| v10 | **0.373** | **6K/16K** | 0/10K | -- | GF(2^61) | -- | Vector oscillator | CUDA | **Failed** |
| **v11** | **0.502** | 0/16K | 0/500K | **~131K** | GF(2^61) | **406M** | Circulant Hamiltonian | CUDA | **Candidate** |

*T4 scalar, not TensorCore

Degree values in **bold** indicate potential concern: 16 is well below the Groebner basis practical limit (~1000), 256 is near it. Values above 1000 are considered resistant based on current solver capabilities. No formal proof of security exists for any version.

## The Three Candidates

| | v3 | v8 | v11 | Blake3 |
|---|---|---|---|---|
| **Tiles/sec (T4)** | 481M | 2.6M* | 406M | ~5-10M (A100) |
| **GB/sec** | 62 | --* | 52 | 2-5 |
| **Time/tile** | 2.1 ns | 384 ns* | 2.5 ns | ~100 ns |
| **Avalanche** | 0.500 | 0.504 | 0.502 | ~0.50 |
| **Algebraic degree** | 65,536 | 256 | ~131K (16x16) | N/A |
| **Field** | GF(2^61) | GF(3.4B) CRT | GF(2^61) | bits |
| **Aliasing** | None | dist 3.4B | None | None |
| **GPU tier** | CUDA | TensorCore | CUDA | CPU |
| **Novel** | Yes | Poseidon-adjacent | Yes | Established |

*v8 on T4 runs scalar (16x16 INT8 wmma needs A100). A100 benchmark pending.
