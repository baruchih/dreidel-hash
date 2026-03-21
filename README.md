# dreidel-hash
My attempt at matrix-native hashing.

A response to [Pearl's Polymath Challenge 5](https://polymath.pearl.club/) after reading [this tweet](https://x.com/i/status/2034028912884556083).

---

Let me be very honest about this:

1. I am no cryptographer or mathematician
2. I never created a hash algorithm or tried to break one
3. I was not familiar before this project with terms like avalanche, weak cells, etc
4. This entire project was a ~6 hour detour while waiting for some models that I train for Substrata to finish
5. It started as a casual conversation with Claude about Pearl's tweet that I saw that day
6. I worked with Claude Code on this. I did not review the code deeply. I suspect that there are security gaps
7. My working assumption is that this is breakable
8. I tried to be as honest and open as possible on everything here
9. This was tremendous fun
10. I'd love to know where it breaks

---

## Three Candidates

One is designed for TensorCore execution (INT8 `wmma`, the smallest field, and in my opinion the least secure). Two are CUDA native (large field, no aliasing). None of them need to leave the GPU for the CPU for hashing.

No formal proof of security exists for any version. The avalanche and collision numbers below are empirical measurements, not guarantees. The algebraic degree suggests some resistance to polynomial-solver-style attacks based on current capabilities, but this has not been formally verified and is not a security proof by itself.

| | v3 | v8 | v11 |
|---|---|---|---|
| **Tiles/sec (T4)** | 481M | 2.6M* | 406M |
| **GB/sec** | 62 | --* | 52 |
| **Avalanche** | 0.500 | 0.504 | 0.502 |
| **Algebraic degree** | 65,536 | 256 | ~131K |
| **Field** | GF(2^61) | GF(3.4B) CRT | GF(2^61) |
| **Designed target** | CUDA | TensorCore (untested) | CUDA |
| **Structure** | Two-field oscillator | Poseidon-adjacent | Circulant Hamiltonian |

*v8 on T4 runs on scalar CUDA cores. 16x16 INT8 wmma needs A100.

For context: Blake3 achieves an estimated ~5-10M tiles/sec on A100 and ~2-5 GB/sec based on reported GPU Blake3 benchmarks. These are cross-hardware estimates, not our measurements.

### v3: Squaring Oscillator (CUDA native)

Scalar damped oscillator in GF(2^61-1) with Vandermonde evaluation. The original dreidel design: two incommensurate fields, charging/release mechanism, Reed-Solomon output.

- 481M tiles/sec measured on T4 (62 GB/sec)
- Avalanche 0.500 measured, algebraic degree 65,536
- No aliasing (large field)
- [Implementation](candidates/dreidel_hash_v3.py) | [Tests](candidates/test_dreidel_v3.py) | [CUDA kernel](cuda/dreidel_v3.cu)

### v8: 4D Dreidel Ball (designed for TensorCore)

16x16 matrix SPN in GF(251) with 4-prime CRT. The design is intended to map cleanly to INT8 wmma TensorCore execution, but this has not been benchmarked on TensorCore hardware. It independently converged on a Poseidon-like architecture. Algebraic degree 256 is below the Groebner basis practical limit (~1000). In my opinion, this is the weakest candidate.

- 2.6M tiles/sec measured on T4 (scalar), A100 TensorCore benchmark pending
- Avalanche 0.504 measured, algebraic degree 256
- Aliasing distance 3.4 billion (4-prime CRT)
- [Implementation](candidates/dreidel_hash_v8.py) | [Tests](candidates/test_dreidel_v8.py) | [CUDA kernel](cuda/dreidel_v7.cu)

### v11: Quantum Wavefunction with Circulant Hamiltonian (CUDA native)

Vector oscillator in GF(2^61-1) where each input row becomes a circulant matrix (input-derived Hamiltonian). Energy-based collective release. State-coupled offset couples both fields throughout the charging phase.

- 406M tiles/sec measured on T4 (52 GB/sec)
- Avalanche 0.502 measured, algebraic degree ~131K (at 16x16 tiles)
- No aliasing (large field)
- [Implementation](candidates/dreidel_hash_v11.py) | [Tests](candidates/test_dreidel_v11.py) | [CUDA kernel](cuda/dreidel_v11.cu)

For the full comparison of all 11 versions, see [comparison.md](comparison.md).

---

## The Journey

The full design document is in [journey.md](journey.md).

It covers pulleys and rotation, Ptolemy's epicycles, two-field Galois arithmetic, the dreidel metaphor, Reed-Solomon evaluation, attack surface analysis, the detour into Poseidon territory, the return to the original physics, and the quantum wavefunction formulation. 11 versions. 3 phases. Every decision, every failure, every benchmark.

---

## Contact

baruchih@gmail.com | [@baruchih](https://x.com/baruchih)
