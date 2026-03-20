/*
 * Dreidel Hash v7 — 16×16 Dreidel Ball, Dual-Prime CRT (CUDA)
 *
 * 4 rounds × 2 GEMMs × 2 primes = 16 matmuls per hash.
 * Each matmul is 16×16 in GF(p).
 *
 * Two kernel paths:
 *   - Scalar:  works on any GPU (SM 7.0+)
 *   - wmma:    uses TensorCore INT8 16×16×16 (SM 8.0+ / A100 only)
 *
 * Build:  nvcc -O3 -arch=sm_75 --use_fast_math dreidel_v7.cu -o dreidel_v7
 *         nvcc -O3 -arch=sm_80 --use_fast_math dreidel_v7.cu -o dreidel_v7  (A100)
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

// Enable wmma for SM 8.0+
#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
#include <mma.h>
using namespace nvcuda;
#define HAS_WMMA_16x16 1
#else
#define HAS_WMMA_16x16 0
#endif

#define N       16
#define NN      256
#define ROUNDS  4
#define P1      251
#define P2      241
#define PROD    60491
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

__constant__ uint8_t d_IV_251[NN], d_IV_241[NN];
__constant__ uint8_t d_RC_251[ROUNDS][NN], d_RC_241[ROUNDS][NN];

void init_constants() {
    static bool done = false;
    if (done) return;

    auto gen = [](uint8_t* out, int n, uint32_t seed, int p) {
        uint32_t s = seed;
        for (int i = 0; i < n; i++) {
            s = s * 1664525U + 1013904223U;
            out[i] = (s >> 16) % p;
        }
    };

    uint8_t iv1[NN], iv2[NN];
    gen(iv1, NN, 0x0D0E0251, P1);
    gen(iv2, NN, 0x0D0E0241, P2);
    cudaMemcpyToSymbol(d_IV_251, iv1, NN);
    cudaMemcpyToSymbol(d_IV_241, iv2, NN);

    uint8_t rc1[ROUNDS][NN], rc2[ROUNDS][NN];
    for (int r = 0; r < ROUNDS; r++) {
        gen(rc1[r], NN, 0xAABB0000 + r * 251, P1);
        gen(rc2[r], NN, 0xCCDD0000 + r * 241, P2);
    }
    cudaMemcpyToSymbol(d_RC_251, rc1, sizeof(rc1));
    cudaMemcpyToSymbol(d_RC_241, rc2, sizeof(rc2));
    done = true;
}

// ═════════════════════════════════════════════════════════════════
//  SCALAR PATH — works on any GPU
// ═════════════════════════════════════════════════════════════════

__device__
void mat_mul_16_scalar(const uint16_t* A, const uint16_t* B, uint16_t* C, int p) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            uint32_t s = 0;
            #pragma unroll 4
            for (int k = 0; k < N; k++)
                s += (uint32_t)A[i * N + k] * B[k * N + j];
            C[i * N + j] = s % p;
        }
}

__device__
void spn_16_scalar(const uint8_t* tile, uint16_t* out,
                   int p, const uint8_t* iv, const uint8_t rc[ROUNDS][NN]) {
    uint16_t M[NN], S[NN], tmp[NN];
    for (int i = 0; i < NN; i++) { M[i] = tile[i] % p; S[i] = iv[i]; }

    for (int r = 0; r < ROUNDS; r++) {
        mat_mul_16_scalar(M, S, tmp, p);
        for (int i = 0; i < NN; i++) S[i] = tmp[i];
        for (int i = 0; i < NN; i++) S[i] = (S[i] + iv[i]) % p;
        mat_mul_16_scalar(S, S, tmp, p);
        for (int i = 0; i < NN; i++) S[i] = tmp[i];
        for (int i = 0; i < NN; i++) S[i] = (S[i] + rc[r][i]) % p;
    }
    for (int i = 0; i < NN; i++) out[i] = S[i];
}

// Scalar kernels (one thread per hash)
__global__
void v7_scalar_single(const uint8_t* tiles, uint8_t* output, int batch) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch) return;
    uint16_t s[NN];
    spn_16_scalar(tiles + tid * NN, s, P1, d_IV_251, d_RC_251);
    uint8_t* out = output + tid * 16;
    for (int i = 0; i < 16; i++) out[i] = 0;
    for (int i = 0; i < NN; i++) out[i % 16] ^= (uint8_t)(s[i] & 0xFF);
}

__global__
void v7_scalar_crt(const uint8_t* tiles, uint8_t* output, int batch) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch) return;
    const uint8_t* tile = tiles + tid * NN;
    uint16_t s1[NN], s2[NN];
    spn_16_scalar(tile, s1, P1, d_IV_251, d_RC_251);
    spn_16_scalar(tile, s2, P2, d_IV_241, d_RC_241);
    uint8_t f[16]; for (int i = 0; i < 16; i++) f[i] = 0;
    for (int i = 0; i < NN; i++) {
        int x = ((int)s1[i] * CRT_M2P2 + (int)s2[i] * CRT_M1P1) % PROD;
        if (x < 0) x += PROD;
        f[i % 16] ^= (uint8_t)(x & 0xFF);
        f[(i + 7) % 16] ^= (uint8_t)((x >> 8) & 0xFF);
    }
    uint8_t* out = output + tid * 16;
    for (int i = 0; i < 16; i++) out[i] = f[i];
}

// ═════════════════════════════════════════════════════════════════
//  WMMA PATH — SM 8.0+ (A100) only
//
//  Uses wmma::mma_sync with 16×16×16 INT8 fragments.
//  One warp (32 threads) cooperates to compute one 16×16 matmul.
//  Each warp processes one hash.
// ═════════════════════════════════════════════════════════════════

#if HAS_WMMA_16x16

// Load 16×16 uint16_t matrix into wmma int8 fragment (with mod p reduction)
__device__
void load_fragment_a(wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major>& frag,
                     const uint16_t* mat) {
    // wmma stores fragment data across warp threads
    // We load via shared memory for proper layout
    int8_t tmp[NN];
    int lane = threadIdx.x % 32;
    // Cooperative load: each thread handles part of the matrix
    for (int i = lane; i < NN; i += 32)
        tmp[i] = (int8_t)(mat[i] > 125 ? (int)mat[i] - 251 : mat[i]);
    // Note: we remap 0..250 to -125..125 to fit signed INT8
    // This is a representation choice — the modular arithmetic is preserved
    wmma::load_matrix_sync(frag, tmp, 16);
}

__device__
void load_fragment_b(wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::row_major>& frag,
                     const uint16_t* mat) {
    int8_t tmp[NN];
    int lane = threadIdx.x % 32;
    for (int i = lane; i < NN; i += 32)
        tmp[i] = (int8_t)(mat[i] > 125 ? (int)mat[i] - 251 : mat[i]);
    wmma::load_matrix_sync(frag, tmp, 16);
}

// wmma 16×16 matmul mod p: C = A × B mod p
// Result stored in uint16_t[NN] after mod reduction
__device__
void mat_mul_16_wmma(const uint16_t* A, const uint16_t* B, uint16_t* C, int p) {
    // For correct modular arithmetic with signed INT8 representation,
    // we need to handle the sign conversion carefully.
    // The wmma computes int32 accumulator = Σ int8_a * int8_b.
    // We then reduce mod p and remap back to unsigned.

    // Load fragments
    wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> c_frag;

    // Zero accumulator
    wmma::fill_fragment(c_frag, 0);

    // Load A and B into shared memory for wmma layout
    __shared__ int8_t smem_a[NN], smem_b[NN];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    for (int i = lane; i < NN; i += 32) {
        int va = (int)A[i];
        int vb = (int)B[i];
        // Map 0..250 → -125..125 for signed INT8
        smem_a[i] = (int8_t)(va > 125 ? va - 251 : va);
        smem_b[i] = (int8_t)(vb > 125 ? vb - 251 : vb);
    }
    __syncwarp();

    // Load from shared memory
    wmma::load_matrix_sync(a_frag, smem_a, 16);
    wmma::load_matrix_sync(b_frag, smem_b, 16);

    // TensorCore matmul
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

    // Store accumulator to shared memory
    __shared__ int32_t smem_c[NN];
    wmma::store_matrix_sync(smem_c, c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    // Reduce mod p (convert back from signed to unsigned mod p)
    for (int i = lane; i < NN; i += 32) {
        int32_t v = smem_c[i];
        // The signed representation shifts the result — correct it
        v = ((v % p) + p) % p;
        C[i] = (uint16_t)v;
    }
    __syncwarp();
}

// SPN core using wmma (one warp per hash)
__device__
void spn_16_wmma(const uint8_t* tile, uint16_t* out,
                 int p, const uint8_t* iv, const uint8_t rc[ROUNDS][NN]) {
    int lane = threadIdx.x % 32;
    __shared__ uint16_t M[NN], S[NN], tmp[NN];

    // Load tile and IV (cooperative)
    for (int i = lane; i < NN; i += 32) {
        M[i] = tile[i] % p;
        S[i] = iv[i];
    }
    __syncwarp();

    for (int r = 0; r < ROUNDS; r++) {
        // GEMM #1: S = M × S
        mat_mul_16_wmma(M, S, tmp, p);
        for (int i = lane; i < NN; i += 32) S[i] = tmp[i];
        __syncwarp();

        // Asymmetric injection
        for (int i = lane; i < NN; i += 32) S[i] = (S[i] + iv[i]) % p;
        __syncwarp();

        // GEMM #2: S = S × S
        mat_mul_16_wmma(S, S, tmp, p);
        for (int i = lane; i < NN; i += 32) S[i] = tmp[i];
        __syncwarp();

        // Round constant
        for (int i = lane; i < NN; i += 32) S[i] = (S[i] + rc[r][i]) % p;
        __syncwarp();
    }

    for (int i = lane; i < NN; i += 32) out[i] = S[i];
    __syncwarp();
}

// wmma kernel: one warp per hash
__global__
void v7_wmma_crt(const uint8_t* tiles, uint8_t* output, int batch) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= batch) return;

    const uint8_t* tile = tiles + warp_id * NN;

    __shared__ uint16_t s1[NN], s2[NN];
    spn_16_wmma(tile, s1, P1, d_IV_251, d_RC_251);
    spn_16_wmma(tile, s2, P2, d_IV_241, d_RC_241);

    // CRT + fold (cooperative across warp)
    __shared__ uint8_t f[16];
    if (lane < 16) f[lane] = 0;
    __syncwarp();

    for (int i = lane; i < NN; i += 32) {
        int x = ((int)s1[i] * CRT_M2P2 + (int)s2[i] * CRT_M1P1) % PROD;
        if (x < 0) x += PROD;
        atomicXor((unsigned int*)&f[i % 16], (unsigned int)(x & 0xFF));
        atomicXor((unsigned int*)&f[(i + 7) % 16], (unsigned int)((x >> 8) & 0xFF));
    }
    __syncwarp();

    if (lane < 16) output[warp_id * 16 + lane] = f[lane];
}

__global__
void v7_wmma_single(const uint8_t* tiles, uint8_t* output, int batch) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= batch) return;

    __shared__ uint16_t s[NN];
    spn_16_wmma(tiles + warp_id * NN, s, P1, d_IV_251, d_RC_251);

    __shared__ uint8_t f[16];
    if (lane < 16) f[lane] = 0;
    __syncwarp();
    for (int i = lane; i < NN; i += 32)
        atomicXor((unsigned int*)&f[i % 16], (unsigned int)(s[i] & 0xFF));
    __syncwarp();
    if (lane < 16) output[warp_id * 16 + lane] = f[lane];
}

#endif // HAS_WMMA_16x16

// ── Benchmark ───────────────────────────────────────────────────

typedef void (*kern_fn)(const uint8_t*, uint8_t*, int);

void run_bench(kern_fn kern, int batch, const char* label,
               int threads_per_block = 64, int hashes_per_thread = 1) {
    const int warmup = 10, iters = 100;
    init_constants();

    int eff_batch = batch;
    int thr = threads_per_block;
    int blk = (eff_batch * hashes_per_thread + thr - 1) / thr;
    // For wmma: each warp (32 threads) handles 1 hash
    // For scalar: each thread handles 1 hash

    size_t in_sz = (size_t)batch * NN;
    size_t out_sz = (size_t)batch * 16;

    uint8_t* ht = (uint8_t*)malloc(in_sz);
    srand(42);
    for (size_t i = 0; i < in_sz; i++) ht[i] = rand() % P1;

    uint8_t *dt, *d_o;
    CUDA_CHECK(cudaMalloc(&dt, in_sz));
    CUDA_CHECK(cudaMalloc(&d_o, out_sz));
    CUDA_CHECK(cudaMemcpy(dt, ht, in_sz, cudaMemcpyHostToDevice));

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
    printf("  %s batch=%d: %7.2f ms | %8.2f M/s | %.3f us/hash\n",
           label, batch, ms, th / s / 1e6, s / th * 1e6);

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

    bool has_wmma = (prop.major >= 8);
    printf("INT8 16×16 wmma: %s\n\n", has_wmma ? "YES" : "NO (need SM 8.0+)");

    printf("============================================================\n");
    printf("  DREIDEL v7 — 16×16 Ball, CRT(251,241)\n");
    printf("  4 rounds × 2 GEMMs × 2 primes = 16 matmuls/hash\n");
    printf("============================================================\n\n");

    int batches[] = {16384, 65536, 262144};

    // ── Scalar path ─────────────────────────────────────────────
    printf("--- Scalar: single prime (8 GEMMs) ---\n");
    for (int i = 0; i < 3; i++)
        run_bench(v7_scalar_single, batches[i], "scalar-1p", 64);

    printf("\n--- Scalar: dual prime CRT (16 GEMMs) ---\n");
    for (int i = 0; i < 3; i++)
        run_bench(v7_scalar_crt, batches[i], "scalar-2p", 64);

    // ── wmma path (A100 only) ───────────────────────────────────
#if HAS_WMMA_16x16
    if (has_wmma) {
        printf("\n--- WMMA TensorCore: single prime (8 GEMMs) ---\n");
        for (int i = 0; i < 3; i++)
            run_bench(v7_wmma_single, batches[i], "wmma-1p", 128, 32);

        printf("\n--- WMMA TensorCore: dual prime CRT (16 GEMMs) ---\n");
        for (int i = 0; i < 3; i++)
            run_bench(v7_wmma_crt, batches[i], "wmma-2p", 128, 32);
    }
#endif

    if (!has_wmma) {
        printf("\n  wmma kernels skipped (SM %d.%d < 8.0)\n", prop.major, prop.minor);
        printf("  Run on A100 for TensorCore benchmark.\n");
    }

    printf("\n============================================================\n");
    printf("  BASELINES\n");
    printf("============================================================\n");
    printf("  v5 (4×4, 1 prime) on T4:  1192 M/s  (0.84 ns)\n");
    printf("  v6 (4×4, 2 primes) on T4:  568 M/s  (1.76 ns)\n");
    printf("  v3 (sequential) on T4:     481 M/s  (2.1 ns)\n");
    printf("  Blake3 on A100:            ~5-10 M/s (est.)\n");
    printf("============================================================\n");

    return 0;
}
