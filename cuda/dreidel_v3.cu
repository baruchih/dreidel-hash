/*
 * Dreidel Hash v3 — CUDA: Squaring nonlinearity (fastest)
 *
 * Build:  nvcc -O3 -arch=sm_75 --use_fast_math dreidel_v3.cu -o dreidel_v3
 * Run:    ./dreidel_v3              (benchmark)
 *         ./dreidel_v3 --verify     (check against Python reference)
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define DREIDEL_P     ((1ULL << 61) - 1)
#define DREIDEL_Q     4294967291U
#define DREIDEL_K     4
#define MAX_K         16
#define MAX_TILE_SIZE 4096

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

// ── Modular arithmetic ──────────────────────────────────────────

__device__ __forceinline__
uint64_t mul_mod_p(uint64_t a, uint64_t b) {
    const uint64_t M = DREIDEL_P;
    uint64_t lo = a * b;
    uint64_t hi = __umul64hi(a, b);
    uint64_t r_lo = lo & M;
    uint64_t r_hi = (hi << 3) | (lo >> 61);
    uint64_t r = r_lo + r_hi;
    if (r >= M) r -= M;
    if (r >= M) r -= M;
    return r;
}

__device__ __forceinline__
uint32_t mul_mod_q(uint32_t a, uint32_t b, uint32_t q) {
    return (uint32_t)((uint64_t)a * b % q);
}

__device__
uint32_t pow_mod_q(uint32_t base, uint32_t exp, uint32_t q) {
    uint64_t result = 1;
    uint64_t b = base % q;
    while (exp > 0) {
        if (exp & 1) result = result * b % q;
        b = b * b % q;
        exp >>= 1;
    }
    return (uint32_t)result;
}

// ── v3 Kernel: squaring + multiplicative input mixing ───────────

__global__
void dreidel_v3_kernel(
    const uint64_t* __restrict__ tiles,
    uint32_t*       __restrict__ output,
    int tile_size,
    int batch_size,
    int k
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    const uint64_t p = DREIDEL_P;
    const uint32_t q = DREIDEL_Q;

    const uint64_t* tile = tiles + (int64_t)tid * tile_size;
    uint32_t* out = output + tid * k;

    // ── Charging: damped oscillator with squaring ───────────────
    uint64_t position = (tile[0] + 1) % p;     // +1: always nonzero
    uint64_t velocity = 1;

    uint32_t coeffs[MAX_K];
    #pragma unroll
    for (int j = 0; j < MAX_K; j++) coeffs[j] = 0;

    for (int t = 0; t < tile_size; t++) {
        uint64_t x = tile[t];

        // Squaring: 1 mul_mod_p (vs 60 for modular inverse in v2)
        uint64_t sq = mul_mod_p(position, position);

        // Damped velocity
        velocity = (velocity - sq + p) % p;

        // Multiplicative input mixing: position * (x+2) + velocity + t
        position = (mul_mod_p(position, (x % p) + 2) + velocity + t) % p;

        // Store coefficient (ring buffer)
        coeffs[t % k] = (uint32_t)(position % q);
    }

    // ── Release ─────────────────────────────────────────────────
    uint32_t last_coeff = (uint32_t)(position % q);
    uint32_t omega2 = last_coeff % (q - 1) + 1;

    uint32_t coeff_vec[MAX_K];
    for (int j = 0; j < k; j++) {
        int idx = (tile_size - k + j) % k;
        if (idx < 0) idx += k;
        coeff_vec[j] = (tile_size >= k) ? coeffs[idx] : coeffs[j];
    }

    // ── Vandermonde evaluation ──────────────────────────────────
    #pragma unroll 4
    for (int i = 0; i < k; i++) {
        uint32_t ep = pow_mod_q(omega2, (uint32_t)(i + 1), q);
        uint64_t val = 0;
        uint32_t ep_pow = 1;
        #pragma unroll 4
        for (int j = 0; j < k; j++) {
            val = (val + (uint64_t)ep_pow * coeff_vec[j]) % q;
            ep_pow = mul_mod_q(ep_pow, ep, q);
        }
        out[i] = (uint32_t)val;
    }
}

// ── Host API ────────────────────────────────────────────────────

void dreidel_v3_gpu(
    const uint64_t* h_tiles, uint32_t* h_output,
    int batch_size, int tile_size, int k = DREIDEL_K
) {
    uint64_t* d_tiles; uint32_t* d_output;
    size_t tb = (size_t)batch_size * tile_size * sizeof(uint64_t);
    size_t ob = (size_t)batch_size * k * sizeof(uint32_t);
    CUDA_CHECK(cudaMalloc(&d_tiles, tb));
    CUDA_CHECK(cudaMalloc(&d_output, ob));
    CUDA_CHECK(cudaMemcpy(d_tiles, h_tiles, tb, cudaMemcpyHostToDevice));
    int threads = 256, blocks = (batch_size + threads - 1) / threads;
    dreidel_v3_kernel<<<blocks, threads>>>(d_tiles, d_output, tile_size, batch_size, k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_output, d_output, ob, cudaMemcpyDeviceToHost));
    cudaFree(d_tiles); cudaFree(d_output);
}

// ── Benchmark ───────────────────────────────────────────────────

void run_benchmark(int batch_size, int tile_size, const char* label) {
    const int k = DREIDEL_K, warmup = 10, iterations = 100;
    printf("--- %s ---\n", label);
    printf("  batch=%d  tile_size=%d  (%d bytes/tile)\n",
           batch_size, tile_size, tile_size * 8);

    size_t n = (size_t)batch_size * tile_size;
    uint64_t* h_tiles = (uint64_t*)malloc(n * sizeof(uint64_t));
    uint32_t* h_output = (uint32_t*)malloc((size_t)batch_size * k * sizeof(uint32_t));
    srand(42);
    for (size_t i = 0; i < n; i++)
        h_tiles[i] = ((uint64_t)rand() << 32) | (uint64_t)rand();

    uint64_t* d_tiles; uint32_t* d_output;
    CUDA_CHECK(cudaMalloc(&d_tiles, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_output, (size_t)batch_size * k * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_tiles, h_tiles, n * sizeof(uint64_t), cudaMemcpyHostToDevice));

    int threads = 256, blocks = (batch_size + threads - 1) / threads;
    for (int i = 0; i < warmup; i++)
        dreidel_v3_kernel<<<blocks, threads>>>(d_tiles, d_output, tile_size, batch_size, k);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iterations; i++)
        dreidel_v3_kernel<<<blocks, threads>>>(d_tiles, d_output, tile_size, batch_size, k);
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    double total_h = (double)batch_size * iterations;
    double total_b = total_h * tile_size * 8;
    double sec = ms / 1000.0;

    printf("  Kernel time: %.2f ms  (%d iters)\n", ms, iterations);
    printf("  Throughput:  %.2f M hashes/sec\n", total_h / sec / 1e6);
    printf("  Bandwidth:   %.2f GB/sec (input)\n", total_b / sec / 1e9);
    printf("  Latency:     %.3f us/hash\n", sec / total_h * 1e6);

    CUDA_CHECK(cudaMemcpy(h_output, d_output, (size_t)batch_size * k * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    printf("  Sample[0]:   ");
    for (int j = k-1; j >= 0; j--) printf("%08x", h_output[j]);
    printf("\n\n");

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_tiles); cudaFree(d_output);
    free(h_tiles); free(h_output);
}

// ── Verification ────────────────────────────────────────────────

void run_verification() {
    printf("=== v3 Verification against Python reference ===\n\n");
    FILE* f = fopen("test_vectors_v3.bin", "rb");
    if (!f) {
        fprintf(stderr, "test_vectors_v3.bin not found.\n"
                        "Run: cd .. && python generate_test_vectors.py --v3\n");
        return;
    }
    int32_t n_vectors, tile_size, k;
    fread(&n_vectors, 4, 1, f); fread(&tile_size, 4, 1, f); fread(&k, 4, 1, f);
    printf("  Vectors: %d   tile_size: %d   k: %d\n\n", n_vectors, tile_size, k);

    int passed = 0, failed = 0;
    for (int v = 0; v < n_vectors; v++) {
        uint64_t tile[MAX_TILE_SIZE]; uint32_t expected[MAX_K], computed[MAX_K];
        fread(tile, sizeof(uint64_t), tile_size, f);
        fread(expected, sizeof(uint32_t), k, f);
        dreidel_v3_gpu(tile, computed, 1, tile_size, k);
        bool ok = true;
        for (int j = 0; j < k; j++) if (computed[j] != expected[j]) { ok = false; break; }
        if (ok) passed++;
        else {
            failed++;
            if (failed <= 5) {
                printf("  FAIL #%d\n    expected: ", v);
                for (int j = k-1; j >= 0; j--) printf("%08x", expected[j]);
                printf("\n    got:      ");
                for (int j = k-1; j >= 0; j--) printf("%08x", computed[j]);
                printf("\n");
            }
        }
    }
    fclose(f);
    printf("\n  Result: %d / %d passed", passed, n_vectors);
    if (failed) printf("  (%d FAILED)", failed);
    printf("\n");
}

// ── Main ────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "--verify") == 0) {
        run_verification();
        return 0;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  (SM %d.%d, %d SMs)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    printf("============================================================\n");
    printf("  DREIDEL HASH v3 — CUDA BENCHMARK (squaring, 0.75 ops/byte)\n");
    printf("============================================================\n\n");

    struct Config { int batch; int tile; const char* label; };
    Config configs[] = {
        {   65536,   16, "4x4 tiles,   64K batch"  },
        {   65536,   64, "8x8 tiles,   64K batch"  },
        {   65536,  256, "16x16 tiles, 64K batch"  },
        {  262144,   16, "4x4 tiles,  256K batch"  },
        {  262144,   64, "8x8 tiles,  256K batch"  },
        { 1048576,   16, "4x4 tiles,    1M batch"  },
    };
    for (auto& c : configs)
        run_benchmark(c.batch, c.tile, c.label);

    printf("============================================================\n");
    printf("  COMPARISON\n");
    printf("============================================================\n");
    printf("  Blake3 on A100:     ~2-5 GB/sec\n");
    printf("  Dreidel v1 on T4:   17-21 GB/sec  (2.5 ops/byte)\n");
    printf("  Dreidel v2:         ~8.1 ops/byte  (60 mul_mod_p per element)\n");
    printf("  Dreidel v3:         ~0.75 ops/byte (2 mul_mod_p per element)\n");
    printf("============================================================\n");

    return 0;
}
