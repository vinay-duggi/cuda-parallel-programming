## Parallel Reduction

**What it does:**
Sums an array of 4M floats in parallel using a tree-based
reduction pattern.

**GPU concept demonstrated:**
Reduction pattern + warp-level thinking + thread synchronization.

Sequential sum: O(N) steps
Parallel reduction: O(log N) steps

With 4M elements: 22 steps instead of 4,194,304 steps.

**How it works:**
Each iteration halves active threads:
- Stride 128: threads 0-127 add elements at offset 128
- Stride 64:  threads 0-63  add elements at offset 64
- ...
- Stride 1:   thread 0      adds element at offset 1
- Thread 0 holds sum of entire block

**Thread synchronization:**
`__syncthreads()` after each stride step - threads must
finish their addition before next iteration reads those values.
Without this - faster threads read stale data - wrong results.

**Two-level reduction:**
Kernel produces one partial sum per block.
Final sum computed by second pass (CPU here, GPU kernel in production).

**From Oak Ridge National Laboratory CUDA Training Series**