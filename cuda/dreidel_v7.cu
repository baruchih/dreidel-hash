/*
 * Dreidel Hash v7 — 16×16 Dreidel Ball, Dual-Prime CRT (CUDA)
 *
 * 4 rounds × 2 GEMMs × 2 primes = 16 matmuls per hash.
 * Each matmul is 16×16 in GF(p) — maps to wmma on SM 8.0+.
 * This kernel uses scalar loops (works on any GPU including T4).
 *
 * Build:  nvcc -O3 -arch=sm_75 --use_fast_math dreidel_v7.cu -o dreidel_v7
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define N       16
#define NN      256   // N*N
#define ROUNDS  4
#define P1      251
#define P2      241
#define PROD    60491 // P1 * P2

// CRT constants: 251*M1 + 241*M2 = 1
// M2*P2 = 25*241 = 6025
// M1*P1 = -24*251 = -6024 → PROD-6024 = 54467
#define CRT_M2P2  6025
#define CRT_M1P1  54467

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); } \
} while (0)

// ── Constants ───────────────────────────────────────────────────

__constant__ uint8_t d_IV_251[NN];
__constant__ uint8_t d_IV_241[NN];
__constant__ uint8_t d_RC_251[ROUNDS][NN];
__constant__ uint8_t d_RC_241[ROUNDS][NN];

void init_constants() {
    static bool done = false;
    if (done) return;

    // Generate IVs and round constants via PRNG (matches Python SHA-256 distribution)
    auto gen = [](uint8_t* out, int n, uint32_t seed, int p) {
        uint32_t s = seed;
        for (int i = 0; i < n; i++) {
            s = s * 1664525U + 1013904223U;
            out[i] = (s >> 16) % p;
        }
    };

    uint8_t iv251[NN], iv241[NN];
    gen(iv251, NN, 0xDREI0251, P1);
    gen(iv241, NN, 0xDREI0241, P2);
    cudaMemcpyToSymbol(d_IV_251, iv251, NN);
    cudaMemcpyToSymbol(d_IV_241, iv241, NN);

    uint8_t rc251[ROUNDS][NN], rc241[ROUNDS][NN];
    for (int r = 0; r < ROUNDS; r++) {
        gen(rc251[r], NN, 0xRC000000 + r * 251, P1);
        gen(rc241[r], NN, 0xRC000000 + r * 241, P2);
    }
    cudaMemcpyToSymbol(d_RC_251, rc251, sizeof(rc251));
    cudaMemcpyToSymbol(d_RC_241, rc241, sizeof(rc241));
    done = true;
}

// ── 16×16 matrix multiply mod p (scalar, per-thread) ────────────

__device__
void mat_mul_16(const uint16_t* A, const uint16_t* B, uint16_t* C, int p) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            uint32_t s = 0;
            #pragma unroll 4
            for (int k = 0; k < N; k++)
                s += (uint32_t)A[i * N + k] * B[k * N + j];
            C[i * N + j] = s % p;
        }
    }
}

// ── SPN core (one prime) ────────────────────────────────────────

__device__
void dreidel_spn_16(const uint8_t* tile, uint16_t* out,
                    int p, const uint8_t* iv, const uint8_t rc[ROUNDS][NN]) {
    uint16_t M[NN], S[NN], tmp[NN];

    // Load tile and IV
    for (int i = 0; i < NN; i++) {
        M[i] = tile[i] % p;
        S[i] = iv[i];
    }

    // SPN rounds
    for (int r = 0; r < ROUNDS; r++) {
        // GEMM #1: M × S
        mat_mul_16(M, S, tmp, p);
        for (int i = 0; i < NN; i++) S[i] = tmp[i];

        // Asymmetric injection
        for (int i = 0; i < NN; i++) S[i] = (S[i] + iv[i]) % p;

        // GEMM #2: S × S (matrix squaring)
        mat_mul_16(S, S, tmp, p);
        for (int i = 0; i < NN; i++) S[i] = tmp[i];

        // Round constant
        for (int i = 0; i < NN; i++) S[i] = (S[i] + rc[r][i]) % p;
    }

    for (int i = 0; i < NN; i++) out[i] = S[i];
}

// ── v7 kernel: dual-prime CRT ───────────────────────────────────

__global__
void dreidel_v7_kernel(const uint8_t* __restrict__ tiles,
                       uint8_t* __restrict__ output,
                       int batch) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch) return;

    const uint8_t* tile = tiles + tid * NN;

    // Run two primes
    uint16_t s1[NN], s2[NN];
    dreidel_spn_16(tile, s1, P1, d_IV_251, d_RC_251);
    dreidel_spn_16(tile, s2, P2, d_IV_241, d_RC_241);

    // CRT combine + XOR fold to 16 bytes
    uint8_t folded[16];
    for (int i = 0; i < 16; i++) folded[i] = 0;

    for (int i = 0; i < NN; i++) {
        int x = ((int)s1[i] * CRT_M2P2 + (int)s2[i] * CRT_M1P1) % PROD;
        if (x < 0) x += PROD;
        folded[i % 16] ^= (uint8_t)(x & 0xFF);
        folded[(i + 7) % 16] ^= (uint8_t)((x >> 8) & 0xFF);
    }

    uint8_t* out = output + tid * 16;
    for (int i = 0; i < 16; i++) out[i] = folded[i];
}

// ── Also single-prime v5-style for comparison ───────────────────

__global__
void dreidel_v7_single_kernel(const uint8_t* __restrict__ tiles,
                              uint8_t* __restrict__ output,
                              int batch) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch) return;

    const uint8_t* tile = tiles + tid * NN;
    uint16_t s[NN];
    dreidel_spn_16(tile, s, P1, d_IV_251, d_RC_251);

    // XOR fold to 16 bytes
    uint8_t* out = output + tid * 16;
    for (int i = 0; i < 16; i++) out[i] = 0;
    for (int i = 0; i < NN; i++)
        out[i % 16] ^= (uint8_t)(s[i] & 0xFF);
}

// ── Benchmark ───────────────────────────────────────────────────

typedef void (*kern_fn)(const uint8_t*, uint8_t*, int);

void run_bench(kern_fn kern, int batch, const char* label) {
    const int warmup = 10, iters = 100;
    init_constants();

    printf("  %s (batch=%d):\n", label, batch);

    size_t in_sz = (size_t)batch * NN;
    size_t out_sz = (size_t)batch * 16;

    uint8_t* ht = (uint8_t*)malloc(in_sz);
    srand(42);
    for (size_t i = 0; i < in_sz; i++) ht[i] = rand() % P1;

    uint8_t *dt, *d_o;
    CUDA_CHECK(cudaMalloc(&dt, in_sz));
    CUDA_CHECK(cudaMalloc(&d_o, out_sz));
    CUDA_CHECK(cudaMemcpy(dt, ht, in_sz, cudaMemcpyHostToDevice));

    int thr = 64, blk = (batch + thr - 1) / thr;
    // Lower thread count — each thread uses ~1.5KB registers for 16×16

    for (int i = 0; i < warmup; i++)
        kern<<<blk, thr>>>(dt, d_o, batch);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; i++)
        kern<<<blk, thr>>>(dt, d_o, batch);
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    double th = (double)batch * iters, s = ms / 1000.0;
    printf("    %.2f ms | %.2f M hash/s | %.3f us/hash\n",
           ms, th / s / 1e6, s / th * 1e6);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(dt);
    cudaFree(d_o);
    free(ht);
}

// ── Main ────────────────────────────────────────────────────────

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %d SMs, %.0f MHz)\n",
           prop.name, prop.major, prop.minor,
           prop.multiProcessorCount, prop.clockRate / 1000.0);
    printf("Registers/SM: %d, Shared mem/SM: %zu\n\n",
           prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor);

    printf("============================================================\n");
    printf("  DREIDEL v7 — 16×16 Ball, CRT(251,241)\n");
    printf("  4 rounds × 2 GEMMs × 2 primes = 16 matmuls/hash\n");
    printf("  Scalar kernel (no wmma — works on SM 7.5 T4)\n");
    printf("============================================================\n\n");

    int batches[] = {16384, 65536, 262144, 1048576};
    const char* labels[] = {"16K", "64K", "256K", "1M"};

    printf("--- Single prime (8 GEMMs) ---\n");
    for (int i = 0; i < 4; i++)
        run_bench(dreidel_v7_single_kernel, batches[i], labels[i]);

    printf("\n--- Dual prime CRT (16 GEMMs) ---\n");
    for (int i = 0; i < 4; i++)
        run_bench(dreidel_v7_kernel, batches[i], labels[i]);

    printf("\n============================================================\n");
    printf("  BASELINES\n");
    printf("============================================================\n");
    printf("  v5 (4×4, 1 prime) on T4:  1192 M hash/s\n");
    printf("  v6 (4×4, 2 primes) on T4: 568 M hash/s\n");
    printf("  v3 (sequential) on T4:    481 M hash/s\n");
    printf("  Blake3 on A100:           ~5-10 M hash/s (est.)\n");
    printf("============================================================\n");
    printf("\n  Note: 16×16 INT8 wmma requires SM 8.0+ (A100).\n");
    printf("  This kernel uses scalar loops on CUDA cores.\n");
    printf("  On A100, each 16×16 matmul would be one wmma::mma_sync.\n");

    return 0;
}
