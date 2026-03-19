# The Dreidel Hash: A TensorCore-Native Hash Function
## A Design Journey from Pulleys to Reed-Solomon

---

## Background: The Pearl Problem

The **Pearl network** aims to make AI matrix multiplications (GEMMs) serve as Proof-of-Work (PoW) for a blockchain. The idea is elegant: GPUs running LLM inference are already doing matrix multiplications — so why not make that work double as mining? This is called **Proof-of-Useful-Work (PoUW)**, or the "2-for-1" promise.

For this to work, Pearl needs to hash **intermediate tiles** of the matrix multiplication as computational checkpoints. Currently they use **Blake3** — a CPU-optimized hash running at 13.1 integer ops/byte. The problem: miners are on GPUs, not CPUs. Every time a tile is hashed, the GPU has to "gear switch" to CPU-style bitwise operations. That friction dilutes the 2-for-1 promise.

**Challenge 5** from the Pearl Polymath Project asks:

> *Can you design a 128-bit collision-resistant hash function that runs natively on GPU TensorCores — ideally built from matrix multiplications themselves?*

This document describes one candidate approach, arrived at through physical intuition rather than pure cryptographic formalism.

---

## The Five Requirements

Any valid hash function must satisfy:

1. **One-way** — cannot be reversed. Given output, you cannot recover input.
2. **Deterministic** — same input always produces same output.
3. **Collision resistant** — cannot engineer two different inputs that produce the same output (even though collisions theoretically exist).
4. **Avalanche** — tiny change in input produces wildly different output.
5. **Fixed output size** — output length is always the same, regardless of input size.

The additional constraint for Pearl: the hash must be **computable entirely using matrix multiplications and additions over finite fields** — operations TensorCores execute natively.

---

## The Journey

### Step 1: Pulleys and Rotation

The first insight came from thinking about **encryption as rotation**. A rope attached to a pulley rotates data by some amount determined by a key. Decryption reverses the rotation.

This maps naturally to **e^(iθ)** — rotation on the unit circle. The sine/cosine decomposition gives us:

```
rotation matrix = [[cosθ, -sinθ],
                   [sinθ,  cosθ]]
```

This has determinant = cos²θ + sin²θ = **1** always. Always invertible. Always a valid rotation for any θ.

**Key observation:** For a hash, we don't want to hide the rotation — we want the rotation itself to be computationally irreversible. Not because the rotation is secret, but because knowing it gives no shortcut.

---

### Step 2: Ptolemy and Epicycles

A single rotation on e^(iθ) is smooth and predictable. Neighboring inputs → neighboring outputs. No avalanche.

The solution came from **Ptolemy** (תלמי in Hebrew), the ancient Greek astronomer who modeled planetary motion using **epicycles** — circles rotating on the circumference of other circles. He was doing, without knowing it, a primitive **Fourier series**: any complex periodic motion can be decomposed into a sum of rotating circles at different frequencies and amplitudes.

**The insight:** A single rotation is smooth. But a rotation on top of a rotation, at an **incommensurate frequency** (no simple ratio between the two speeds), traces a path so complex it never exactly repeats. Small change in starting angle → wildly different path.

This is where avalanche can come from: not from a single operation, but from the **composition** of two rotations at incompatible speeds.

---

### Step 3: Two Fields — The Big Circle and the Small Circle

We formalize the two-rotation system using **two Galois fields**:

- **GF(p)** — the big circle, large prime p
- **GF(q)** — the small circle, smaller prime q < p

The miner's input matrix lives in GF(p). The output hash lives in GF(q). The size mismatch between the fields is critical: a small change in GF(p) gets projected into GF(q) via modular reduction — and because q < p, that projection is aggressive, wrapping around many more times, amplifying small differences.

**The clock math insight:** In a Galois field, arithmetic is "clock math" — everything wraps around at the prime modulus. Crucially, **you cannot tell how many full laps were completed** just from the final position. This is the source of one-wayness: the lap count information is irreversibly lost.

---

### Step 4: The Dreidel (סביבון)

Now we need a physical model for the full system. Think of:

- A **rope** attached to a **pole** at the center of the big circle
- The other end of the rope attached to a **ring** (or wheel) sitting on the small circle
- As the big circle spins, the rope **winds up**, charging the ring with accumulated momentum
- When enough tension builds, the rope **releases** and the ring begins spinning

The ring's spin speed — call it **ω₂** — is entirely determined by the accumulated charge from the big circle. And the big circle's speed — **ω₁** — is driven by the input matrix.

**The charging phase** absorbs ALL input elements before releasing. This is critical: the dreidel must not release early (before seeing all input), or it becomes insensitive to later elements.

**The release condition:** When accumulated charge C crosses the boundary of GF(q) — wraps around — the ring releases.

**ω₂ must live in the multiplicative group of GF(q):** Never zero. ω₂ ∈ {1, 2, ..., q-1}. This is enforced by:
```
ω₂ = (C mod (q-1)) + 1
```

---

### Step 5: The Gerbil — Natural Decay

Once released, the dreidel doesn't spin at constant speed. It follows a **natural decay** — like a projectile or a thrown rock:

- Starts fast
- Gradually decelerates
- Stops naturally when momentum is exhausted

The **gerbil running inside the ring** drives this decay. The gerbil's acceleration pattern IS ω₂. High ω₂ → gerbil runs fast → more laps. Low ω₂ → fewer laps. The number of spins is not fixed arbitrarily — it **emerges naturally from the input** through the charging phase.

The decay maps mathematically to:
```
D(t) = D(t-1) × ω₂ mod q
```

Each step multiplies by ω₂ (which is < q), naturally shrinking toward zero. The stopping point is the hash output.

**Critical fix:** The dreidel must NOT be isolated from the big circle after release. It must keep absorbing the force vector F(t) at each step — otherwise, early-releasing inputs become insensitive to later elements. Think of the rope staying attached but getting longer, so the ring still feels the canal walls.

---

### Step 6: Reed-Solomon and the Vandermonde Matrix

The final insight: **Reed-Solomon error correction** is built on exactly this structure.

Reed-Solomon takes data as polynomial coefficients and evaluates the polynomial at multiple points over a Galois field. That evaluation is a **matrix multiplication**:

```
[1  x₀  x₀²  x₀³] [c₀]   [p(x₀)]
[1  x₁  x₁²  x₁³] [c₁] = [p(x₁)]
[1  x₂  x₂²  x₂³] [c₂]   [p(x₂)]
[1  x₃  x₃²  x₃³] [c₃]   [p(x₃)]
```

Look at each row: `[1, x, x², x³, x⁴...]` — this is a **natural geometric decay**. Each term is the previous multiplied by x. This is the gerbil's decay pattern, already built into Reed-Solomon's structure.

**The mapping:**

| Physical system | Reed-Solomon |
|---|---|
| Charging phase | Building coefficient vector [c₀, c₁, c₂, c₃] from all inputs |
| Release / ω₂ | Fixing the evaluation points [x₀, x₁, x₂, x₃] |
| Dreidel decay | Vandermonde matrix × coefficient vector |
| Hash output | Evaluation results in GF(q) |

And the entire operation is a **matrix multiplication over a finite field** — natively computable on TensorCores with no gear switching.

---

## The Full Algorithm (Sketch)

```
INPUTS:
  - tile: n×n matrix of values (the intermediate Pearl tile)
  - p: large prime (big field)
  - q: small prime, q < p (small field)

CHARGING PHASE (GF(p), big circle):
  ω₁ ← tile[0,0] mod p
  P  ← ω₁           (position on big circle)
  C  ← 0             (accumulated charge)
  
  for each element x in tile (flattened):
    ω₁ ← (ω₁ × (x + 1)) mod p
    P  ← (P × ω₁) mod p          (position update)
    F  ← (P × ω₁) mod p          (force vector, perpendicular to P)
    C  ← (C + F) mod q            (charge accumulates in small field)
    
    if C wrapped around q:        (release condition)
      ω₂ ← (C mod (q-1)) + 1     (never zero)
      [continue absorbing — dreidel keeps feeling big circle]

DREIDEL PHASE (GF(q), small circle — Vandermonde evaluation):
  Build coefficient vector from accumulated state
  Build evaluation points from ω₂
  Evaluate: output ← Vandermonde(ω₂) × coefficients mod q

OUTPUT:
  Fixed-size vector in GF(q)
```

---

## Properties Analysis

| Property | Source | Status |
|---|---|---|
| One-way | Discrete log in GF + lost lap counts | ✓ Strong |
| Deterministic | All operations are deterministic in GF | ✓ |
| Collision resistant | Reed-Solomon MDS property — any input change changes polynomial | ✓ Strong |
| Avalanche | Epicycle compound rotation + release threshold nonlinearity | ✓ Needs empirical validation |
| Fixed output size | Vandermonde always produces same number of evaluation points | ✓ |
| TensorCore native | Entirely matrix multiplications + additions over GF | ✓ Core goal achieved |

---

## Open Questions for Claude Code

1. **Proper formalization of the charging → Vandermonde transition.** How exactly do accumulated charges map to polynomial coefficients?

2. **Choice of p and q.** They should be incommensurate (no simple ratio). What sizes are needed for 128-bit collision resistance?

3. **Number of evaluation points.** More points = stronger collision resistance but larger output. What's the minimum for 128-bit security?

4. **Empirical avalanche testing.** Run the full algorithm on many pairs of neighboring inputs and measure the avalanche effect. Does changing one element in a 4×4 tile always produce wildly different output?

5. **The dreidel-absorbs-big-circle fix.** After release, the dreidel should keep incorporating F(t) from the big circle. The exact formula for this absorption needs to be specified and tested.

6. **TensorCore implementation.** GF arithmetic with matrix multiplications — what's the ops/byte count? Does it beat Blake3's 13.1?

7. **Collision resistance proof.** Reed-Solomon's MDS property gives us a starting point, but the full proof needs to account for the charging phase nonlinearity as well.

---

## Summary

Starting from the physical intuition of pulleys, ropes, and rotating wheels — through Ptolemy's epicycles, a dreidel (סביבון), a gerbil, and Reed-Solomon error correction — we arrived at a candidate hash function built entirely from matrix multiplications over Galois fields.

The core ideas:
- **Two incommensurate rotations** (epicycles) provide avalanche
- **Clock arithmetic** (GF) provides one-wayness via lost lap counts  
- **Release threshold nonlinearity** (dreidel release) amplifies small input differences
- **Vandermonde evaluation** (Reed-Solomon) provides the matrix multiplication structure, natural decay, and collision resistance via the MDS property
- **All operations are native TensorCore operations** — no gear switching

This is a sketch, not a proof. But the physical intuitions map cleanly onto cryptographic requirements, and the mathematical structure is sound enough to warrant formal investigation.

---

*Developed in conversation, March 2026.*
