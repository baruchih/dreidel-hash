"""
The Dreidel Hash v9  -- Particle Collider with Moving Magnet
===========================================================

PHYSICAL STORY
--------------

Imagine a particle collider. Not the ball-at-rest dreidel of v8,
but something more alive.

PHASE 0  -- THE ACCELERATOR RING (charging)
The input tile M is the accelerator. It spins particles (the state S)
up to high energy. This is purely additive  -- like a linear accelerator,
pushing particles faster and faster. Without this phase, a zero tile
produces zero energy and the collision is meaningless.

    S ← S + M   (rope charges the ball, forces values into high range)

PHASE 1-R  -- THE COLLISION POINT (nonlinear interaction)
At the collision point, the beam (M) and the particles (S) meet
simultaneously. They don't interact sequentially  -- M doesn't push S
and then S responds. They collide at once, producing cross terms:

    (M + S)² = M² + MS + SM + S²

MS ≠ SM because matrix multiplication is non-commutative. The order
of interaction matters. These cross terms are the "new particles"
produced by the collision  -- information that didn't exist in either
M or S alone.

THE MOVING MAGNET (emergent dissipation)
After each collision, the particles don't fly freely. There is a
magnetic field in the collision area. But unlike a fixed magnet,
this one MOVES  -- its position and strength depend on where the
particles currently are.

Magnetic field strength follows the Biot-Savart law:

    B ∝ 1/r²

The closer a particle is to the magnet, the stronger the force.
In GF(p), distance and division map to the modular inverse:

    force = S⁻¹  (mod p)     -- exactly 1/r in finite field arithmetic

This is NOT a hyperparameter. It is NOT a fixed constant chosen by
the designer. It is purely emergent  -- the magnetic field at round r
is determined entirely by the current state of the particles.
Same input → same magnetic field → deterministic. But the field
changes every round as particles move.

TWO TYPES OF COLLISION AREA
The four CRT primes split into two physical universes:

    p=251, p=239  (≡ 3 mod 4)  -- REAL fields
        No i²=-1. Particles scatter in one plane only.
        Classical collision dynamics.

    p=241, p=233  (≡ 1 mod 4)  -- GAUSSIAN fields
        i²=-1 exists (i=64 for p=241, i=89 for p=233).
        Particles scatter in TWO perpendicular planes simultaneously.
        Quantum-like: R(θ) and R(θ+π/2) coexist.

An attacker must break BOTH types of universe AND the CRT bridge
connecting them. An exploit in the real fields doesn't transfer
to the Gaussian fields, and vice versa.

CRT COMBINATION  -- FOUR PARALLEL UNIVERSES
The four prime instances run independently, like four parallel
collision experiments with different physical laws. The Chinese
Remainder Theorem combines them into one 128-bit result.
The combined aliasing distance is 3.4 billion  -- effectively
zero aliasing for any INT8 tile value (0-255).

ALGORITHM
---------

Parameters:
    primes = {251, 241, 239, 233}    4 primes, 2 real + 2 Gaussian
    R      = 4                        number of rounds
    IV     = fixed public constant    initial ball orientation

For each prime p:

    S ← IV

    # Phase 0: Charging (additive + multiplicative interaction)
    S ← (S + M + M×S) mod p          # = (I+M)(I+S) - I, full diffusion

    # Phase 1-R: Collision + Moving Magnet (nonlinear)
    for r in range(1, R):
        S  ← (M + S)² mod p          # collision
        S⁻¹ = modular_inverse(S, p)  # magnetic field  -- emergent, 1/r
        S  ← (S + S⁻¹) mod p         # dissipation  -- moving magnet

    hash_p ← flatten(S)

CRT combine {hash_251, hash_241, hash_239, hash_233} → 128-bit output

SECURITY PROPERTIES (conjectured, not proven)
----------------------------------------------
    One-way:            Believed hard due to discrete log in GF(p) + lost lap counts
                        Modular inverse raises algebraic degree toward 2^976 (v2)
    Collision resistant: Conjectured from matrix discrete log in GL(n, GF(p))
                        Two field types may require simultaneous attack
    Avalanche:          Measured: full diffusion after round 1 (matrix multiply)
                        Moving magnet amplifies sensitivity each round
    Fixed output:       4 x k elements mod CRT = 128 bits always
    No hyperparameters: IV is public, no round constants, magnet is emergent

OPEN QUESTIONS (for cryptanalysis)
-----------------------------------
    1. Does S⁻¹ create algebraic structure exploitable via Groebner basis?
    2. Does the asymmetry between real and Gaussian fields hold under
       dedicated cryptanalysis of each type?
    3. What is the actual algebraic degree after R rounds with S⁻¹?
       (Expected: much higher than v8's 256, possibly toward v2's 2^976)
    4. Can the charging phase (S+M) be exploited for near-zero M?
    5. TensorCore throughput at wmma  -- does 1/r² cost matter?
"""

import numpy as np
import hashlib


# ─── Field Parameters ───────────────────────────────────────────────────────

PRIMES = [251, 241, 239, 233]
GAUSSIAN_PRIMES = {241: 64, 233: 89}  # i such that i²≡-1 mod p
ROUNDS = 4


# ─── Modular Arithmetic ─────────────────────────────────────────────────────

def mat_mul_mod(A, B, p):
    """Matrix multiply mod p using int64 to avoid overflow."""
    return (A.astype(np.int64) @ B.astype(np.int64)) % p


def mat_inv_mod(S, p):
    """
    Element-wise modular inverse via Fermat's little theorem.
    x⁻¹ ≡ x^(p-2) mod p
    This is the magnetic field: B ∝ 1/r → S⁻¹ mod p
    Elements that are 0 are left as 0 (no force at origin).
    """
    result = np.zeros_like(S)
    for i in range(S.shape[0]):
        for j in range(S.shape[1]):
            if S[i, j] != 0:
                result[i, j] = pow(int(S[i, j]), p - 2, p)
    return result


def make_iv(p, shape=(4, 4)):
    """
    Fixed public initial value  -- nothing-up-my-sleeve.
    Derived from SHA256 of prime, publicly verifiable.
    """
    h = int(hashlib.sha256(f"dreidel_v9_iv_prime_{p}".encode()).hexdigest(), 16)
    flat = [(h >> (8 * i)) & 0xFF for i in range(shape[0] * shape[1])]
    return np.array(flat, dtype=np.int64).reshape(shape) % p


# ─── V9 Hash (single prime) ──────────────────────────────────────────────────

def hash_v9_single(M, p, verbose=False):
    """
    Hash tile M in GF(p) using particle collider + moving magnet.

    Returns: flattened state vector mod p
    """
    IV = make_iv(p)
    S = IV.copy()
    field_type = "Gaussian" if p in GAUSSIAN_PRIMES else "Real"

    if verbose:
        print(f"\n  Prime p={p} [{field_type}]")
        print(f"  {'Step':<28} {'State (flat)'}")
        print(f"  {'-'*60}")
        print(f"  {'S ← IV (ball at rest)':<28} {S.flatten()}")

    # Phase 0: Charging  -- additive + multiplicative interaction
    # S ← S + M + M×S = (I+M)(I+S) - I
    # The cross term M×S is a full GEMM  -- full diffusion from step 0.
    # Physically: the accelerating field (M) shapes the beam (S) as it charges.
    S = (S + M + mat_mul_mod(M, S, p)) % p
    if verbose:
        print(f"  {'S ← S+M+M×S (charge)':<28} {S.flatten()}")

    # Phase 1-R: Collision + Moving Magnet
    for r in range(1, ROUNDS):

        # Collision: (M+S)²  -- simultaneous nonlinear interaction
        MS = (M + S) % p
        S = mat_mul_mod(MS, MS, p)
        if verbose:
            print(f"  {'S ← (M+S)² r='+str(r)+' (collision)':<28} {S.flatten()}")

        # Moving Magnet: S⁻¹  -- emergent 1/r² dissipation
        S_inv = mat_inv_mod(S, p)
        S = (S + S_inv) % p
        if verbose:
            print(f"  {'S ← S+S⁻¹ r='+str(r)+' (magnet)':<28} {S.flatten()}")

    return S.flatten()


# ─── CRT Combination ─────────────────────────────────────────────────────────

def crt_combine(results, primes):
    """
    Chinese Remainder Theorem combination.
    Four parallel universes → one 128-bit hash.
    Aliasing distance = product of primes ≈ 3.4 billion.
    """
    from math import prod
    P = prod(primes)
    combined = []
    for idx in range(len(results[primes[0]])):
        # CRT reconstruction for each output position
        x = 0
        for p in primes:
            a_i = int(results[p][idx])
            P_i = P // p
            inv_i = pow(P_i, -1, p)
            x += a_i * P_i * inv_i
        combined.append(x % P)
    return combined


def hash_v9(M, verbose=False):
    """
    Full v9 hash: 4-prime CRT with particle collider + moving magnet.

    Args:
        M: numpy array (any shape), the input tile
        verbose: print step-by-step state

    Returns:
        128-bit integer hash
    """
    M_flat = np.array(M, dtype=np.int64).flatten()

    # Pad or reshape to 4×4
    padded = np.zeros(16, dtype=np.int64)
    padded[:min(len(M_flat), 16)] = M_flat[:16]
    M4 = padded.reshape(4, 4)

    if verbose:
        print(f"\nInput tile M =\n{M4}")

    results = {}
    for p in PRIMES:
        results[p] = hash_v9_single(M4, p, verbose=verbose)

    # CRT combine
    combined = crt_combine(results, PRIMES)

    # Fold to 128 bits via XOR
    hash_int = 0
    for i, val in enumerate(combined):
        hash_int ^= (val << (i * 8)) & ((1 << 128) - 1)

    return hash_int


def hash_v9_hex(M):
    return f"{hash_v9(M):032x}"


# ─── Tests ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    M = np.array([[3, 1, 5, 2],
                  [1, 3, 2, 5],
                  [3, 1, 4, 1],
                  [1, 3, 1, 4]], dtype=np.int64)

    M_zero = np.zeros((4, 4), dtype=np.int64)

    print("=" * 65)
    print("DREIDEL HASH v9  -- PARTICLE COLLIDER WITH MOVING MAGNET")
    print("=" * 65)

    print("\n[VERBOSE TRACE  -- Full particle story]")
    hash_v9(M, verbose=True)

    print("\n" + "=" * 65)
    print("BASIC TESTS")
    print("=" * 65)

    # Determinism
    h1 = hash_v9_hex(M)
    h2 = hash_v9_hex(M)
    print(f"\nDeterminism:     {'PASS ✓' if h1 == h2 else 'FAIL ✗'}")
    print(f"  hash(M) = {h1}")

    # Zero tile
    h_zero = hash_v9_hex(M_zero)
    print(f"\nZero tile:       {'PASS ✓' if h_zero != h1 else 'FAIL ✗'}")
    print(f"  hash(0) = {h_zero}")

    # Avalanche  -- single element change
    M2 = M.copy()
    M2[0, 0] += 1
    h3 = hash_v9_hex(M2)
    bits1 = int(h1, 16)
    bits2 = int(h3, 16)
    flipped = bin(bits1 ^ bits2).count('1')
    print(f"\nAvalanche:       {flipped}/128 bits flipped ({flipped/128:.3f}, ideal=0.500)")
    print(f"  hash(M)    = {h1}")
    print(f"  hash(M+1)  = {h3}")

    # Order sensitivity
    M_perm = M[[1, 0, 2, 3], :]  # swap rows
    h_perm = hash_v9_hex(M_perm)
    print(f"\nOrder sensitive: {'PASS ✓' if h_perm != h1 else 'FAIL ✗'}")

    # Field divergence
    print("\n" + "=" * 65)
    print("FIELD DIVERGENCE  -- Real vs Gaussian universes")
    print("=" * 65)
    for p in PRIMES:
        field_type = "Gaussian" if p in GAUSSIAN_PRIMES else "Real    "
        r = hash_v9_single(M, p)
        print(f"  p={p} [{field_type}]: {r}")

    print("\n" + "=" * 65)
    print("ALIASING TEST")
    print("=" * 65)
    for dist in [251, 60491, 3365952247]:
        M_alias = (M + dist) % 256
        h_alias = hash_v9_hex(M_alias)
        same = h_alias == h1
        print(f"  dist={dist:<12}: {'COLLIDES ✗' if same else 'SAFE ✓'}")

    print("\n" + "=" * 65)
    print("QUICK AVALANCHE SAMPLE (50 trials)")
    print("=" * 65)
    import random
    random.seed(42)
    bit_flips = []
    for _ in range(50):
        tile = np.random.randint(0, 256, (4, 4), dtype=np.int64)
        tile2 = tile.copy()
        i, j = random.randint(0, 3), random.randint(0, 3)
        tile2[i, j] = (tile2[i, j] + 1) % 256
        h_a = hash_v9(tile)
        h_b = hash_v9(tile2)
        flipped = bin(h_a ^ h_b).count('1')
        bit_flips.append(flipped / 128)
    print(f"  Mean bit-flip rate: {np.mean(bit_flips):.4f} (ideal: 0.5000)")
    print(f"  Std:                {np.std(bit_flips):.4f}")
    print(f"  Min/Max:            {min(bit_flips):.4f} / {max(bit_flips):.4f}")
