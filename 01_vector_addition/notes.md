## Vector Addition

**What it does:**
Adds two arrays A and B element-wise into C in parallel on the GPU.

**GPU concept demonstrated:**
Basic 1D thread indexing - each thread handles one element:

idx = threadIdx.x + blockIdx.x * blockDim.x

With 4096 elements and block size 256, we launch 16 blocks × 256 threads = 4096 threads total — one per element.

**Key idea:**
The GPU executes thousands of threads simultaneously. What would take 4096 sequential additions on CPU happens in a single parallel step on GPU.

**From Oak Ridge National Laboratory CUDA Training Series - Homework 1 Q2**