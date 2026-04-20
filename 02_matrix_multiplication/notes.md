## Naive Matrix Multiplication

**What it does:**
Multiplies two 4096x4096 matrices A and B into result matrix C
where each element C[i][j] = dot product of row i of A and column j of B.

**GPU concept demonstrated:**
2D thread indexing and basic parallel decomposition.

Each thread computes exactly one element of the output matrix C.
With a 4096x4096 matrix that means 16,777,216 threads running
simultaneously - each doing its own dot product independently.

**Thread indexing - 2D:**
Unlike vector addition which uses 1D indexing, matrix multiplication
needs 2D indexing to map threads to matrix positions:

thread x index: idx = threadIdx.x + blockDim.x * blockIdx.x  → column
thread y index: idy = threadIdx.y + blockDim.y * blockIdx.y  → row

Block size is 16x16 = 256 threads per block.
Grid size covers entire matrix:
grid = (DSIZE + block_size - 1) / block_size in both dimensions.

**The dot product:**
Each thread computes:
C[row][col] = sum of A[row][i] * B[i][col] for i = 0 to N

This inner loop runs N times per thread - accessing global memory
on every iteration - which is the performance bottleneck.

**Why this is called naive:**
Every thread reads its entire row of A and column of B directly
from slow global memory (~400-600 cycles per access).
For a 4096x4096 matrix each thread makes 4096 global memory reads
for A and 4096 for B = 8192 slow memory accesses per thread.

This is exactly the problem that tiled matrix multiplication solves
by loading tiles into fast shared memory instead.

**Memory access pattern:**
- A[idy*ds+i] - row-major access, sequential - good for coalescing
- B[i*ds+idx]  - column-major access, strided - causes uncoalesced reads
  this is another performance issue tiling fixes

**Timing:**
The code measures initialization time separately from compute time
to isolate the GPU kernel performance from host memory allocation.

**Verification:**
Since A is filled with 1.0 and B with 2.0, every element of C
should equal A_val * B_val * DSIZE = 1.0 * 2.0 * 4096 = 8192.0
The verification loop checks every element against this expected value.

**From Oak Ridge National Laboratory CUDA Training Series - Homework 1 Q3**