## Tiled Matrix Multiplication

**What it does:**
Multiplies two NxN matrices using shared memory tiling to
reduce global memory accesses.

**GPU concept demonstrated:**
Shared memory optimization - the most important GPU optimization technique.

Global memory access costs ~400-600 cycles.
Shared memory access costs ~4 cycles - 100x faster.

Threads in a block cooperate to load a TILE of A and B into
shared memory. Each value is loaded from global memory exactly
once per tile, then reused by all threads in the tile.

**Thread synchronization:**
`__syncthreads()` is called twice per tile iteration:
1. After loading - all threads must finish writing to shared memory
   before any thread reads from it
2. After computing — all threads must finish reading before the next
   iteration overwrites shared memory

**Performance vs naive:**
Naive matmul: DSIZE^3 global memory reads
Tiled matmul: DSIZE^3 / TILE_SIZE global memory reads
With TILE_SIZE=16: 16x reduction in global memory traffic

**From Oak Ridge National Laboratory CUDA Training Series**