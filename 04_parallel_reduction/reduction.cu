// Parallel Reduction - CUDA
// Demonstrates: warp-level thinking, thread synchronization,
//               reduction patterns, shared memory
// Key concept: reduce N elements to single sum in O(log N) steps
//              instead of O(N) sequential

#include <stdio.h>
#include <stdlib.h>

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

const int DSIZE     = 1 << 22;   // 4M elements = 4194304
const int BLOCK_SIZE = 256;       // threads per block

// ─── Why Parallel Reduction? ──────────────────────────────────────────────────
// Problem: sum an array of N numbers
//
// Sequential (CPU):
// for i in range(N): total += arr[i]   ← O(N) steps
//
// Parallel reduction (GPU):
// Step 1: each thread adds 2 elements  → N/2 partial sums
// Step 2: each thread adds 2 partials  → N/4 partial sums
// Step 3: ...
// Step log2(N): 1 final sum            → O(log N) steps
//
// With 4M elements: 22 steps instead of 4M steps
// ─────────────────────────────────────────────────────────────────────────────

__global__ void reduce(float *input, float *output, int ds) {

    // ── Shared memory for this block's partial sums ───────────────────────
    __shared__ float partial_sum[BLOCK_SIZE];

    // ── Global and local thread indices ──────────────────────────────────
    int tid  = threadIdx.x;                          // local index in block
    int gidx = threadIdx.x + blockIdx.x * blockDim.x; // global index

    // ── Load one element per thread into shared memory ────────────────────
    // Each thread loads its element
    // Boundary check — last block may have fewer elements
    if (gidx < ds)
        partial_sum[tid] = input[gidx];
    else
        partial_sum[tid] = 0.0f;    // pad with zero

    // ── Synchronize — all threads must finish loading ─────────────────────
    __syncthreads();

    // ── Reduction loop ────────────────────────────────────────────────────
    // Each iteration halves the number of active threads
    // stride starts at half block size and halves each step
    //
    // Iteration 1 (stride=128): threads 0-127 add elements 128-255
    // Iteration 2 (stride=64):  threads 0-63  add elements 64-127
    // Iteration 3 (stride=32):  threads 0-31  add elements 32-63
    // ...
    // Iteration 8 (stride=1):   thread 0      adds element 1
    // Result: partial_sum[0] = sum of all 256 elements in this block

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {

        // Only threads with index < stride are active this iteration
        if (tid < stride)
            partial_sum[tid] += partial_sum[tid + stride];

        // ── Synchronize after each step ───────────────────────────────────
        // Critical — threads must finish their addition before
        // next iteration reads those values
        // Without this — faster threads would read stale data
        __syncthreads();
    }

    // ── Write block result to output ──────────────────────────────────────
    // Only thread 0 writes — it has the sum for this entire block
    // Output has one element per block
    // Final sum = sum of all output elements (done on CPU here)
    if (tid == 0)
        output[blockIdx.x] = partial_sum[0];
}

int main() {

    float *h_A, *h_result, *d_A, *d_result;
    int num_blocks = (DSIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Allocate host memory
    h_A      = new float[DSIZE];
    h_result = new float[num_blocks];  // one partial sum per block

    // Initialize — fill with 1.0f so expected sum = DSIZE
    float expected_sum = 0.0f;
    for (int i = 0; i < DSIZE; i++) {
        h_A[i] = 1.0f;
        expected_sum += h_A[i];
    }
    printf("Expected sum: %f\n", expected_sum);

    // Allocate device memory
    cudaMalloc(&d_A,      DSIZE      * sizeof(float));
    cudaMalloc(&d_result, num_blocks * sizeof(float));
    cudaCheckErrors("cudaMalloc failure");

    // Copy input to device
    cudaMemcpy(d_A, h_A, DSIZE * sizeof(float), cudaMemcpyHostToDevice);
    cudaCheckErrors("cudaMemcpy H2D failure");

    // Launch kernel
    // Each block reduces BLOCK_SIZE elements to one partial sum
    reduce<<<num_blocks, BLOCK_SIZE>>>(d_A, d_result, DSIZE);
    cudaCheckErrors("kernel launch failure");

    // Copy partial sums back to host
    cudaMemcpy(h_result, d_result, num_blocks * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaCheckErrors("cudaMemcpy D2H failure");

    // Final reduction on CPU — sum the partial sums
    // In production this would be a second GPU kernel
    float gpu_sum = 0.0f;
    for (int i = 0; i < num_blocks; i++)
        gpu_sum += h_result[i];

    printf("GPU sum:      %f\n", gpu_sum);

    // Verify
    if (fabs(gpu_sum - expected_sum) < 0.5f)
        printf("Success! Results match.\n");
    else
        printf("MISMATCH! Expected %f got %f\n", expected_sum, gpu_sum);

    // Cleanup
    delete[] h_A;
    delete[] h_result;
    cudaFree(d_A);
    cudaFree(d_result);

    return 0;
}