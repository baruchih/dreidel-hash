"""
Adversarial collision testing for Dreidel Hash v1, v2, v3.

Three attack angles:
  1. Trajectory convergence  -- vary x₀, look for state collisions
  2. Product collision (v1) / fixed-point steering (v3)
  3. Coefficient collision  -- vary x₀, look for hash collisions

These are not random tests  -- they model what a real attacker would try.
"""

import time
import math
import random
from collections import defaultdict

from dreidel_hash import dreidel_hash, DEFAULT_P, DEFAULT_Q, DEFAULT_K
from dreidel_hash_v2 import dreidel_hash_v2
from dreidel_hash_v3 import dreidel_hash_v3

P = DEFAULT_P
Q = DEFAULT_Q
K = DEFAULT_K
SQRT_P = int(math.isqrt(P))

# ── Internals: expose state trajectories ─────────────────────────

def v1_trajectory(tile, p=P, q=Q, k=K):
    """Return list of (omega1, position, force) at each step."""
    flat = [int(x) for x in tile]
    omega1 = flat[0] % p or 1
    position = omega1
    states = []
    for x in flat:
        omega1 = (omega1 * ((x % p) + 1)) % p
        position = (position * omega1) % p
        force = (position * omega1) % p
        states.append((omega1, position, force))
    return states


def v2_trajectory(tile, p=P):
    """Return list of (position, velocity) at each step."""
    flat = [int(x) for x in tile]
    position = flat[0] % p or 1
    velocity = 1
    states = []
    for t, x in enumerate(flat):
        decel = pow(position, p - 2, p)
        velocity = (velocity - decel) % p
        position = (position + velocity + x + t) % p
        states.append((position, velocity))
    return states


def v3_trajectory(tile, p=P):
    """Return list of (position, velocity) at each step."""
    flat = [int(x) for x in tile]
    position = (flat[0] + 1) % p
    velocity = 1
    states = []
    for t, x in enumerate(flat):
        sq = position * position % p
        velocity = (velocity - sq) % p
        position = (position * (x + 2) + velocity + t) % p
        states.append((position, velocity))
    return states


# ═════════════════════════════════════════════════════════════════
#  TEST 1: Trajectory convergence
#
#  Fix x₁...x₁₅, vary x₀ across N values.
#  At each step t, check if any two x₀ values produce the same
#  (position, velocity) state.  If so → collision from that step on.
# ═════════════════════════════════════════════════════════════════

def test_trajectory_convergence(traj_fn, version, n_trials=2_000_000):
    print(f"\n  [{version}] Trajectory convergence ({n_trials:,} x₀ values)...")
    random.seed(42)
    fixed = [random.randint(0, 2**32) for _ in range(15)]
    tile_size = 16

    # For each step, map state → first x₀ that produced it
    step_maps = [dict() for _ in range(tile_size)]
    collisions = []

    t0 = time.time()
    for x0 in range(n_trials):
        tile = [x0] + fixed
        states = traj_fn(tile)
        for step, state in enumerate(states):
            if state in step_maps[step]:
                prev_x0 = step_maps[step][state]
                collisions.append((x0, prev_x0, step, state))
                if len(collisions) <= 3:
                    print(f"    CONVERGENCE: x₀={x0} and x₀={prev_x0} "
                          f"share state at step {step}")
            else:
                step_maps[step][state] = x0

    elapsed = time.time() - t0
    print(f"    Convergences found: {len(collisions)}")
    print(f"    Time: {elapsed:.1f}s  ({n_trials/elapsed:.0f} trajectories/sec)")

    if collisions:
        # Verify: do the colliding inputs actually produce the same hash?
        x0_a, x0_b, step, _ = collisions[0]
        tile_a = [x0_a] + fixed
        tile_b = [x0_b] + fixed
        if version == "v1":
            ha, hb = dreidel_hash(tile_a), dreidel_hash(tile_b)
        elif version == "v2":
            ha, hb = dreidel_hash_v2(tile_a), dreidel_hash_v2(tile_b)
        else:
            ha, hb = dreidel_hash_v3(tile_a), dreidel_hash_v3(tile_b)
        match = "YES  -- COLLISION!" if ha == hb else "No (states diverge after)"
        print(f"    Hash match for first convergence: {match}")
        print(f"      hash(A) = {ha:032x}")
        print(f"      hash(B) = {hb:032x}")

    return len(collisions)


# ═════════════════════════════════════════════════════════════════
#  TEST 2a: v1 product collision
#
#  ω₁_final = ω₁_init × ∏(x_i + 1) mod p
#  Find two different x₀ values where the product chain gives
#  the same final ω₁.  This exploits v1's commutativity.
# ═════════════════════════════════════════════════════════════════

def test_v1_product_collision(n_trials=2_000_000):
    print(f"\n  [v1] Product collision ({n_trials:,} trials)...")
    random.seed(42)
    fixed = [random.randint(0, 2**32) for _ in range(15)]

    # Compute ∏(x_i + 1) mod p for varying x₀
    products = {}
    collisions = 0

    t0 = time.time()
    for x0 in range(n_trials):
        tile = [x0] + fixed
        # Compute the cumulative product
        prod = 1
        for x in tile:
            prod = prod * ((x % P) + 1) % P
        if prod in products:
            collisions += 1
            if collisions <= 3:
                prev = products[prod]
                print(f"    PRODUCT COLLISION: x₀={x0} and x₀={prev} "
                      f"→ same ∏(x_i+1) mod p")
        else:
            products[prod] = x0

    elapsed = time.time() - t0
    print(f"    Product collisions: {collisions}")
    print(f"    Time: {elapsed:.1f}s")
    # Birthday bound: expect collision around √p ≈ 2^30.5 ≈ 1.5B trials
    print(f"    Birthday bound: ~{SQRT_P:,} trials (~2^{math.log2(SQRT_P):.1f})")
    return collisions


# ═════════════════════════════════════════════════════════════════
#  TEST 2b: v3 fixed-point steering
#
#  Find x₀ values where position lands near √p (making position²
#  wrap to ~0 mod p, stalling the oscillator).
# ═════════════════════════════════════════════════════════════════

def test_v3_fixed_points(n_trials=2_000_000):
    print(f"\n  [v3] Fixed-point steering ({n_trials:,} trials)...")
    random.seed(42)
    fixed = [random.randint(0, 2**32) for _ in range(15)]

    # After step 0, check how close position is to √p
    near_sqrt = []
    threshold = P // 10000  # within 0.01% of √p

    t0 = time.time()
    for x0 in range(n_trials):
        tile = [x0] + fixed
        states = v3_trajectory(tile)

        # Check each step for near-√p positions
        stall_steps = 0
        for step, (pos, vel) in enumerate(states):
            # position² mod p ≈ 0 when position ≈ √p or position ≈ p-√p
            sq = pos * pos % P
            # "Small" means sq < threshold or sq > P - threshold
            if sq < threshold or sq > P - threshold:
                stall_steps += 1

        if stall_steps >= 3:
            near_sqrt.append((x0, stall_steps))
            if len(near_sqrt) <= 3:
                print(f"    x₀={x0}: {stall_steps} steps near √p")

    elapsed = time.time() - t0
    print(f"    Inputs with ≥3 stall steps: {len(near_sqrt)}")
    if near_sqrt:
        max_stalls = max(s for _, s in near_sqrt)
        print(f"    Max consecutive stalls: {max_stalls}")
    print(f"    Time: {elapsed:.1f}s")
    return len(near_sqrt)


# ═════════════════════════════════════════════════════════════════
#  TEST 3: Hash collision (direct)
#
#  Fix x₁...x₁₅, vary x₀ across N values, collect hashes.
#  Birthday bound for 128-bit hash: 2^64.  With N=2M (2^21),
#  probability of collision ≈ N²/2^128 ≈ 2^-86.  Should be zero.
# ═════════════════════════════════════════════════════════════════

def test_hash_collision(hash_fn, version, n_trials=2_000_000):
    print(f"\n  [{version}] Direct hash collision ({n_trials:,} trials)...")
    random.seed(42)
    fixed = [random.randint(0, 2**32) for _ in range(15)]

    hashes = {}
    collisions = 0

    t0 = time.time()
    for x0 in range(n_trials):
        tile = [x0] + fixed
        h = hash_fn(tile)
        if h in hashes:
            collisions += 1
            if collisions <= 3:
                prev = hashes[h]
                print(f"    HASH COLLISION: x₀={x0} and x₀={prev}")
                print(f"      hash = {h:032x}")
        else:
            hashes[h] = x0

    elapsed = time.time() - t0
    print(f"    Collisions: {collisions}")
    print(f"    Time: {elapsed:.1f}s  ({n_trials/elapsed:.0f} hashes/sec)")
    return collisions


# ═════════════════════════════════════════════════════════════════
#  TEST 4: Algebraic degree estimation
#
#  Treat x₀ as a variable, trace how position depends on it.
#  In v1, the dependency is multiplicative (low degree).
#  In v3, squaring doubles the degree each step.
# ═════════════════════════════════════════════════════════════════

def test_algebraic_degree():
    print("\n  Algebraic degree analysis (theoretical)...")

    # v1: omega1 = omega1_init * ∏(x_i + 1) mod p
    # position depends on intermediate omegas multiplicatively
    # Degree in x₀: after step 0, omega1 = (x₀+1), position = omega1_init * omega1
    # After step 1: omega1 = (x₀+1)*(x₁+1), position *= omega1
    # position after n steps is a polynomial of degree O(n) in x₀
    print("    v1: position is degree ~n in x₀ (multiplicative chain)")
    print("         After 16 steps: degree ≤ 16")
    print("         Groebner basis attack: feasible for degree 16")

    # v2: decel = position^(p-2), which is degree p-2 in position
    # After one step, degree explodes to p-2 ≈ 2^61
    # This is effectively infinite  -- algebraic attacks are infeasible
    print("    v2: position⁻¹ has degree p-2 ≈ 2^61 per step")
    print("         After 16 steps: degree ≈ (2^61)^16 = 2^976")
    print("         Groebner basis attack: completely infeasible")

    # v3: sq = position², degree doubles each step
    # After one step: degree 2 (squaring)
    # After two steps: degree 4 (square of degree-2)
    # After n steps: degree 2^n
    # After 16 steps: 2^16 = 65536
    print("    v3: squaring doubles degree each step")
    print("         After 16 steps: degree ≈ 2^16 = 65,536")
    print("         Groebner basis attack: infeasible for degree 65K")
    print("         (practical limit for Groebner: degree ~100-1000)")


# ═════════════════════════════════════════════════════════════════
#  TEST 5: v1 commutativity exploit
#
#  Find two different orderings of the same multiset that produce
#  different position chains but probe whether the hash is
#  weakened by the commutative ω₁ product.
# ═════════════════════════════════════════════════════════════════

def test_v1_commutativity(n_trials=100_000):
    print(f"\n  [v1] Commutativity-aware collision search ({n_trials:,} trials)...")
    random.seed(42)

    # Strategy: generate random multisets of 16 elements.
    # For each multiset, try many permutations and check if any
    # two permutations produce the same hash.
    # v1's ω₁ product is commutative, so the final ω₁ is the same
    # for all permutations.  The question: does the position chain
    # produce enough divergence to prevent hash collisions?

    collisions = 0
    t0 = time.time()

    for trial in range(1000):
        # Random 16-element multiset
        base = sorted([random.randint(0, 2**16) for _ in range(16)])

        # Hash many permutations
        perm_hashes = {}
        for p_trial in range(n_trials // 1000):
            perm = base.copy()
            random.shuffle(perm)
            perm_key = tuple(perm)
            h = dreidel_hash(list(perm))
            if h in perm_hashes:
                prev_perm = perm_hashes[h]
                if perm_key != prev_perm:
                    collisions += 1
                    if collisions <= 3:
                        print(f"    PERMUTATION COLLISION at trial {trial}!")
                        print(f"      perm A: {list(prev_perm)[:6]}...")
                        print(f"      perm B: {list(perm_key)[:6]}...")
            else:
                perm_hashes[h] = perm_key

    elapsed = time.time() - t0
    print(f"    Permutation collisions: {collisions}")
    print(f"    (tested {1000} multisets × {n_trials//1000} permutations each)")
    print(f"    Time: {elapsed:.1f}s")
    return collisions


# ═════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("ADVERSARIAL COLLISION TESTING  -- Dreidel Hash v1, v2, v3")
    print("=" * 65)

    # ── Test 1: Trajectory convergence ───────────────────────────
    print("\n" + "─" * 65)
    print("TEST 1: Trajectory convergence (2M x₀ values, fixed x₁..x₁₅)")
    print("─" * 65)

    # v1 uses (omega1, position) as state
    test_trajectory_convergence(
        lambda tile: [(s[0], s[1]) for s in v1_trajectory(tile)],
        "v1")
    test_trajectory_convergence(v2_trajectory, "v2", n_trials=50_000)
    test_trajectory_convergence(v3_trajectory, "v3")

    # ── Test 2: Structure-specific attacks ───────────────────────
    print("\n" + "─" * 65)
    print("TEST 2: Structure-specific attacks")
    print("─" * 65)

    test_v1_product_collision()
    test_v3_fixed_points()

    # ── Test 3: Direct hash collision ────────────────────────────
    print("\n" + "─" * 65)
    print("TEST 3: Direct hash collision (2M x₀ values)")
    print("─" * 65)

    test_hash_collision(dreidel_hash, "v1")
    test_hash_collision(dreidel_hash_v2, "v2", n_trials=50_000)
    test_hash_collision(dreidel_hash_v3, "v3")

    # ── Test 4: Algebraic degree ─────────────────────────────────
    print("\n" + "─" * 65)
    print("TEST 4: Algebraic degree of output in x₀")
    print("─" * 65)

    test_algebraic_degree()

    # ── Test 5: v1 commutativity exploit ─────────────────────────
    print("\n" + "─" * 65)
    print("TEST 5: v1 commutativity exploit (permutation collisions)")
    print("─" * 65)

    test_v1_commutativity()

    # ── Summary ──────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print("""
  The adversarial tests model three real attack strategies:

  1. Trajectory convergence: can two different x₀ values lead to
     the same internal state at some step?  If yes → automatic
     collision from that step onward.

  2. Structural exploits: v1's commutative product, v3's fixed
     points near √p where the oscillator stalls.

  3. Direct collision: brute-force birthday search on the hash
     output space (128-bit, expecting 0 at 2^21 trials).

  4. Algebraic degree: how hard is it to express the hash as a
     polynomial in one input and solve for collisions?
     v1: degree ~16 (attackable)
     v3: degree ~65K (infeasible)
     v2: degree ~2^976 (impossible)

  5. Commutativity: v1's ω₁ product is order-independent.
     Can permutations of the same multiset collide?
""")


if __name__ == "__main__":
    main()
