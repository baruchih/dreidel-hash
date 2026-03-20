/*
 * Dreidel Hash v11 — Quantum Wavefunction with State-Coupled Circulant Hamiltonian
 *
 * Per row: H = circulant(row, offset), position = H @ position + velocity
 * offset = position[0] mod q mod n — couples GF(p) and GF(q)
 * Release: collective energy Σ(position²) wraps around GF(q)
 * Output: Vandermonde evaluation with vector ω₂ in GF(q)
 *
 * n+1 GEMMs per hash (n=4 for 4×4 tiles)
 * All arithmetic in GF(2^61-1) — 64-bit Mersenne prime, CUDA cores
 *
 * Build: nvcc -O3 -arch=sm_75 --use_fast_math dreidel_v11.cu -o dreidel_v11
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define P       ((1ULL << 61) - 1)   // Mersenne prime
#define Q       4294967291U          // largest prime < 2^32
#define N       4                    // tile width (4×4)
#define NN      16                   // N*N

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); } \
} while (0)

// ── Mersenne prime modular multiply ─────────────────────────────

__device__ __forceinline__
uint64_t mul_mod_p(uint64_t a, uint64_t b) {
    const uint64_t M = P;
    uint64_t lo = a * b;
    uint64_t hi = __umul64hi(a, b);
    uint64_t r = (lo & M) + ((hi << 3) | (lo >> 61));
    if (r >= M) r -= M;
    if (r >= M) r -= M;
    return r;
}

__device__
uint32_t pow_mod_q(uint32_t base, uint32_t exp, uint32_t q) {
    uint64_t r = 1, b = base % q;
    while (exp > 0) {
        if (exp & 1) r = r * b % q;
        b = b * b % q;
        exp >>= 1;
    }
    return (uint32_t)r;
}

// ── IV: first primes (accelerator geometry) ─────────────────────

__constant__ uint64_t d_IV[N] = {2, 3, 5, 7};

// ── v11 kernel: one thread per hash ─────────────────────────────

__global__
void dreidel_v11_kernel(
    const uint64_t* __restrict__ tiles,   // [batch × NN]
    uint32_t*       __restrict__ output,  // [batch × N] (first N elements of Vandermonde)
    int batch_size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    const uint64_t* tile = tiles + tid * NN;

    // ── Initialization ──────────────────────────────────────────
    uint64_t position[N], velocity[N];
    for (int j = 0; j < N; j++) {
        position[j] = (d_IV[j] + tile[j]) % P;
        velocity[j] = 1;
    }

    // Coefficient accumulation: k=N channels, each length N
    uint64_t coeffs[N][N];
    for (int j = 0; j < N; j++)
        for (int c = 0; c < N; c++)
            coeffs[j][c] = 0;

    uint64_t energy = 0;
    bool released = false;
    uint32_t omega2[N];

    // ── Charging Phase ──────────────────────────────────────────
    for (int r = 0; r < N; r++) {
        // Load row
        uint64_t row[N];
        for (int j = 0; j < N; j++)
            row[j] = tile[r * N + j] % P;

        // State-dependent circulant offset
        int offset = (int)(position[0] % Q % N);

        // Build circulant H and compute H @ position + velocity
        // H[i][j] = row[(j - i + offset) % N]
        uint64_t new_pos[N];

        // Damped oscillator: sq and velocity update
        uint64_t sq[N];
        for (int j = 0; j < N; j++) {
            sq[j] = mul_mod_p(position[j], position[j]);
            velocity[j] = (velocity[j] + P - sq[j]) % P;
        }

        // Circulant GEMM: new_pos[i] = Σ_j H[i][j] * position[j] + velocity[i]
        for (int i = 0; i < N; i++) {
            uint64_t acc = 0;
            for (int j = 0; j < N; j++) {
                int idx = ((j - i + offset) % N + N) % N;
                // acc += row[idx] * position[j], accumulated then mod P
                uint64_t prod = mul_mod_p(row[idx], position[j]);
                acc = (acc + prod) % P;
            }
            new_pos[i] = (acc + velocity[i]) % P;
        }

        for (int j = 0; j < N; j++)
            position[j] = new_pos[j];

        // Coefficient accumulation in GF(q)
        uint32_t force[N], oq[N], w[N];
        for (int j = 0; j < N; j++) {
            force[j] = (uint32_t)(position[j] % Q);
            oq[j] = force[j];
            w[j] = oq[j];
        }
        for (int c = 0; c < N; c++) {
            for (int j = 0; j < N; j++) {
                coeffs[c][j] = (coeffs[c][j] + (uint64_t)force[j] * w[j]) % Q;
                w[j] = (uint32_t)((uint64_t)w[j] * oq[j] % Q);
            }
        }

        // Collective energy
        uint64_t e_new = 0;
        for (int j = 0; j < N; j++) {
            uint32_t pq = (uint32_t)(position[j] % Q);
            e_new += (uint64_t)pq * pq;
        }
        e_new = e_new % Q;

        // Release detection
        if (!released && r > 0 && e_new < energy) {
            released = true;
            for (int j = 0; j < N; j++)
                omega2[j] = (uint32_t)(position[j] % (Q - 1)) + 1;
        }
        energy = e_new;
    }

    // Fallback
    if (!released) {
        for (int j = 0; j < N; j++)
            omega2[j] = (uint32_t)(position[j] % (Q - 1)) + 1;
    }

    // ── Vandermonde evaluation ──────────────────────────────────
    // V[i][j] = omega2[i]^j mod Q
    // out[i] = Σ_j V[i][j] * coeffs[j][col] mod Q
    // Take first N output elements (one per row of V, col=0)
    uint32_t* out = output + tid * N;

    for (int i = 0; i < N; i++) {
        uint64_t val = 0;
        uint32_t ep_pow = 1;
        for (int j = 0; j < N; j++) {
            val = (val + (uint64_t)ep_pow * (uint32_t)coeffs[j][0]) % Q;
            ep_pow = (uint32_t)((uint64_t)ep_pow * omega2[i] % Q);
        }
        out[i] = (uint32_t)val;
    }
}

// ── Benchmark ───────────────────────────────────────────────────

void run_bench(int batch, const char* label) {
    const int warmup = 10, iters = 100;

    printf("  %s (batch=%d):\n", label, batch);

    size_t in_sz = (size_t)batch * NN * sizeof(uint64_t);
    size_t out_sz = (size_t)batch * N * sizeof(uint32_t);

    uint64_t* ht = (uint64_t*)malloc(in_sz);
    srand(42);
    for (size_t i = 0; i < (size_t)batch * NN; i++)
        ht[i] = ((uint64_t)rand() << 32) | (uint64_t)rand();

    uint64_t* dt;
    uint32_t* d_o;
    CUDA_CHECK(cudaMalloc(&dt, in_sz));
    CUDA_CHECK(cudaMalloc(&d_o, out_sz));
    CUDA_CHECK(cudaMemcpy(dt, ht, in_sz, cudaMemcpyHostToDevice));

    int thr = 256, blk = (batch + thr - 1) / thr;

    for (int i = 0; i < warmup; i++)
        dreidel_v11_kernel<<<blk, thr>>>(dt, d_o, batch);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; i++)
        dreidel_v11_kernel<<<blk, thr>>>(dt, d_o, batch);
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    double th = (double)batch * iters, s = ms / 1000.0;
    double bytes_per = NN * 8;  // 16 × uint64 = 128 bytes per tile
    printf("    %.2f ms | %.2f M hash/s | %.2f GB/s | %.3f us/hash\n",
           ms, th / s / 1e6, th * bytes_per / s / 1e9, s / th * 1e6);

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    cudaFree(dt);
    cudaFree(d_o);
    free(ht);
}

// ── Main ────────────────────────────────────────────────────────

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %d SMs, %.0f MHz)\n\n",
           prop.name, prop.major, prop.minor,
           prop.multiProcessorCount, prop.clockRate / 1000.0);

    printf("============================================================\n");
    printf("  DREIDEL v11 — Quantum Wavefunction + Circulant Hamiltonian\n");
    printf("  GF(2^61-1), 4×4 tiles, n+1=%d GEMMs/hash\n", N + 1);
    printf("  State-coupled circulant offset, energy release\n");
    printf("============================================================\n\n");

    int batches[] = {65536, 262144, 1048576, 4194304};
    const char* labels[] = {"64K", "256K", "1M", "4M"};

    for (int i = 0; i < 4; i++)
        run_bench(batches[i], labels[i]);

    printf("\n============================================================\n");
    printf("  BASELINES\n");
    printf("============================================================\n");
    printf("  v3 (scalar oscillator) on T4:  481 M/s, 62 GB/s\n");
    printf("  v5 (4×4 ball) on T4:          1192 M/s\n");
    printf("  v8 (16×16 CRT) on T4:          2.6 M/s (scalar)\n");
    printf("  Blake3 on A100:                ~5-10 M/s\n");
    printf("============================================================\n");

    return 0;
}
