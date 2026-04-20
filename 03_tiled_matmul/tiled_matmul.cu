// Tiled Matrix Multiplication - CUDA
// Demonstrates: shared memory, thread synchronization, memory hierarchy
// Key concept: tiles loaded into fast shared memory to avoid
// repeated slow global memory reads

#include <stdio.h>
#include <time.h>

#define cudaCheckErrors(msg) \
    do { \
        cudaError_t __err = cudaGetLastError(); \
        if (__err != cudaSuccess) { \
            fprintf(stderr, "Fatal error: %s (%s at %s:%d)\n", \
                msg, cudaGetErrorString(__err), \
                __FILE__, __LINE__); \
            fprintf(stderr, "*** FAILED - ABORTING\n"); \
            exit(1); \
        } \
    } while (0)

const int DSIZE = 4096;
const int TILE_SIZE = 16;   // tile fits in shared memory
                             // 16x16 = 256 threads per block
const float A_val = 1.0f;
const float B_val = 2.0f;

// ─── Why Tiling? ──────────────────────────────────────────────────────────────
// Naive matmul: each thread reads an entire row of A and column of B
// from global memory — slow, ~400-600 cycles per access
//
// Tiled matmul: threads cooperate to load a TILE of A and B into
// shared memory — fast, ~4 cycles per access
// Each value loaded from global memory only ONCE per tile
// Then reused by all threads in the tile
// ─────────────────────────────────────────────────────────────────────────────

__global__ void mmul_tiled(const float *A, const float *B, float *C, int ds) {

    // ── Shared memory tiles ───────────────────────────────────────────────
    // __shared__ = stored in fast on-chip shared memory
    // Shared between all threads in the same block
    // Much faster than global memory — ~100x
    // Limited size — typically 48KB per block
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    // ── Thread and block indices ──────────────────────────────────────────
    int tx = threadIdx.x;   // thread position within tile (column)
    int ty = threadIdx.y;   // thread position within tile (row)

    // Global row and column this thread is responsible for
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    float temp = 0.0f;  // accumulate dot product result

    // ── Tile loop ─────────────────────────────────────────────────────────
    // Number of tiles needed to cover the full matrix width
    int num_tiles = (ds + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {

        // ── Load one tile of A into shared memory ─────────────────────────
        // Each thread loads exactly one element
        // Together all 256 threads load the entire 16x16 tile
        if (row < ds && (t * TILE_SIZE + tx) < ds)
            tile_A[ty][tx] = A[row * ds + t * TILE_SIZE + tx];
        else
            tile_A[ty][tx] = 0.0f;  // padding for boundary tiles

        // ── Load one tile of B into shared memory ─────────────────────────
        if ((t * TILE_SIZE + ty) < ds && col < ds)
            tile_B[ty][tx] = B[(t * TILE_SIZE + ty) * ds + col];
        else
            tile_B[ty][tx] = 0.0f;  // padding for boundary tiles

        // ── Synchronize — critical step ───────────────────────────────────
        // ALL threads in block must finish loading before ANY thread
        // starts computing with the tile data
        // Without this — some threads might read tiles before others
        // finish writing — data race!
        __syncthreads();

        // ── Compute partial dot product using tile ────────────────────────
        // Now reading from fast shared memory — not slow global memory
        for (int i = 0; i < TILE_SIZE; i++)
            temp += tile_A[ty][i] * tile_B[i][tx];

        // ── Synchronize again ─────────────────────────────────────────────
        // All threads must finish computing before any thread
        // overwrites the shared memory tiles in the next iteration
        __syncthreads();
    }

    // ── Write result to global memory ─────────────────────────────────────
    if (row < ds && col < ds)
        C[row * ds + col] = temp;
}

int main() {

    float *h_A, *h_B, *h_C, *d_A, *d_B, *d_C;
    clock_t t0, t1, t2;
    double t1sum = 0.0, t2sum = 0.0;

    t0 = clock();

    // Allocate and initialize host memory
    h_A = new float[DSIZE * DSIZE];
    h_B = new float[DSIZE * DSIZE];
    h_C = new float[DSIZE * DSIZE];
    for (int i = 0; i < DSIZE * DSIZE; i++) {
        h_A[i] = A_val;
        h_B[i] = B_val;
        h_C[i] = 0.0f;
    }

    t1 = clock();
    t1sum = ((double)(t1 - t0)) / CLOCKS_PER_SEC;
    printf("Init took %f seconds. Begin compute\n", t1sum);

    // Allocate device memory
    cudaMalloc(&d_A, DSIZE * DSIZE * sizeof(float));
    cudaMalloc(&d_B, DSIZE * DSIZE * sizeof(float));
    cudaMalloc(&d_C, DSIZE * DSIZE * sizeof(float));
    cudaCheckErrors("cudaMalloc failure");

    // Copy to device
    cudaMemcpy(d_A, h_A, DSIZE * DSIZE * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, DSIZE * DSIZE * sizeof(float), cudaMemcpyHostToDevice);
    cudaCheckErrors("cudaMemcpy H2D failure");

    // Launch kernel
    // Each block is TILE_SIZE x TILE_SIZE threads
    // Grid covers entire matrix
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((DSIZE + TILE_SIZE - 1) / TILE_SIZE,
              (DSIZE + TILE_SIZE - 1) / TILE_SIZE);

    mmul_tiled<<<grid, block>>>(d_A, d_B, d_C, DSIZE);
    cudaCheckErrors("kernel launch failure");

    // Copy result back
    cudaMemcpy(h_C, d_C, DSIZE * DSIZE * sizeof(float), cudaMemcpyDeviceToHost);
    cudaCheckErrors("cudaMemcpy D2H failure");

    t2 = clock();
    t2sum = ((double)(t2 - t1)) / CLOCKS_PER_SEC;
    printf("Done. Tiled compute took %f seconds\n", t2sum);

    // Verify
    for (int i = 0; i < DSIZE * DSIZE; i++) {
        if (fabs(h_C[i] - A_val * B_val * DSIZE) > 0.001f) {
            printf("Mismatch at %d: was %f, expected %f\n",
                   i, h_C[i], A_val * B_val * DSIZE);
            return -1;
        }
    }
    printf("Success! Tiled matmul verified.\n");

    // Cleanup
    delete[] h_A; delete[] h_B; delete[] h_C;
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

    return 0;
}