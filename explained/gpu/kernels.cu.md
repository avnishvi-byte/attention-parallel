# gpu/kernels.cu

**What this file is for:** all the GPU code. Five kernels (functions that run on the GPU, marked
`__global__`) and two host functions that launch them in the right order:

| Step | gpu_naive | gpu_tiled |
| --- | --- | --- |
| 1. scores S = Q K^T / sqrt(d) | `scores_naive` | `scores_tiled` |
| 2. softmax of every row of S | `softmax_rows` | `softmax_rows` (same kernel) |
| 3. output O = P V | `output_naive` | `output_tiled` |

**Used by:** `gpu/main_gpu.cu` (one GPU) and `mpi/main_mpi.cpp` (one GPU per rank).

## A few CUDA words used below

* **Thread:** runs the kernel code once. Thousands run at the same time.
* **Block:** a group of threads (here 16 x 16 = 256, or 256 in a line for the softmax) that run on the same
  multiprocessor, can share fast **shared memory**, and can wait for each other with `__syncthreads()`.
* **Grid:** all the blocks of one kernel launch.
* `threadIdx` is the position of a thread inside its block, `blockIdx` the position of the block inside the
  grid, `blockDim` the size of a block. Each has `.x` and `.y`.
* **Global memory:** the large GPU memory (40 or 80 GB on an A100). Slow compared with shared memory.
* **Warp:** 32 threads that execute together. In a 16 x 16 block, one warp is two rows of 16 threads
  (`threadIdx.x` changes fastest).
* **Coalesced access:** when the 32 threads of a warp read neighbouring addresses, the hardware combines
  them into a few large transactions. Scattered reads are much slower.

Throughout, the example sizes are **L = 4096 and d = 64** (one GPU).

## The code, chunk by chunk

### Chunk 1 (lines 1 to 4)

```cuda
#include <cmath>

#include "kernels.h"

```

`<cmath>` provides the `INFINITY` constant, and `kernels.h` provides `TILE`, `SOFTMAX_THREADS`,
`CUDA_CHECK` and the declarations of the two host functions defined at the end of this file.

### Chunk 2 (lines 5 to 7)

```cuda
// One thread per (i, j): S[i][j] = dot(Q[i], K[j]) * scale, or -inf when causal masks j > i.
__global__ void scores_naive(const float* Q, const float* K, float* S, int num_q, int L, int d,
                             float scale, bool causal) {
```

**Kernel 1, `scores_naive`.** The comment says what one thread does: compute one score S[i][j].
`__global__` marks a kernel: it runs on the GPU and is launched from the CPU. The parameters are the
device pointers Q, K, S, the sizes, the scale 1 / sqrt(d) and the causal flag.

### Chunk 3 (lines 8 to 10)

```cuda
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_q || j >= L) return;
```

Each thread works out which score it owns. `i` (the query row) comes from the y direction and `j` (the
key) from the x direction: block number times block size plus position inside the block. For example the
thread at `threadIdx = (3, 5)` in block `blockIdx = (2, 1)` gets j = 2 * 16 + 3 = 35 and i = 1 * 16 + 5 = 21.
The grid is rounded up to whole blocks, so some threads at the edge fall outside the matrix; they return
immediately.

### Chunk 4 (lines 11 to 15)

```cuda
    if (causal && j > i) {
        S[(size_t)i * L + j] = -INFINITY;
        return;
    }

```

With the causal mask, a word may not look at later words. For j > i the score is set to minus infinity;
the softmax then turns it into exactly 0, because exp(-infinity) = 0. The thread returns early because it
has nothing else to do. Line 15 is blank.

### Chunk 5 (lines 16 to 19)

```cuda
    float dot = 0.0f;
    for (int k = 0; k < d; ++k) dot += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
    S[(size_t)i * L + j] = dot * scale;
}
```

The dot product of query row i and key row j, each d numbers long, done by a simple loop that reads both
from global memory, then scaled and written to S[i][j]. `(size_t)` makes the index arithmetic 64-bit,
because i * L can exceed the 32-bit range for very large L. Line 19 ends the kernel.

### Chunk 6 (lines 20 to 22)

```cuda

// One block per row: tree reductions in shared memory for the row max and the row sum.
__global__ void softmax_rows(float* S, int L) {
```

**Kernel 2, `softmax_rows`.** One block of 256 threads handles one whole row of S, in place: when the
kernel ends, the row holds probabilities instead of scores. "Tree reduction" means combining 256 values
in log2(256) = 8 halving steps.

### Chunk 7 (lines 23 to 26)

```cuda
    __shared__ float red[SOFTMAX_THREADS];
    float* row = S + (size_t)blockIdx.x * L;
    const int t = threadIdx.x;

```

`red` is an array of 256 floats in **shared memory**: one slot per thread, visible to all threads of the
block, much faster than global memory. `row` points to the start of this block's row (block x number =
row number). `t` is this thread's number, 0 to 255.

### Chunk 8 (lines 27 to 30)

```cuda
    float local_max = -INFINITY;
    for (int j = t; j < L; j += blockDim.x) local_max = fmaxf(local_max, row[j]);
    red[t] = local_max;
    __syncthreads();
```

Step 1, the row maximum. A row has L = 4096 entries but the block has only 256 threads, so each thread
walks through the row with stride 256: thread t looks at entries t, t + 256, t + 512, ... (16 entries
each). Neighbouring threads read neighbouring entries, so the reads are coalesced. Each thread writes its
own maximum into `red[t]`. `__syncthreads()` waits until all 256 threads have written, before anyone reads.

### Chunk 9 (lines 31 to 35)

```cuda
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] = fmaxf(red[t], red[t + stride]);
        __syncthreads();
    }
    const float row_max = red[0];
```

The tree reduction for the max. With stride 128, threads 0 to 127 each compare their slot with the slot
128 places further on. Then stride 64, 32, 16, 8, 4, 2, 1. After 8 steps `red[0]` holds the maximum of
the whole row. The `__syncthreads()` inside the loop makes every step finish before the next one reads
its results. Every thread then copies the final value into its own `row_max`.

### Chunk 10 (lines 36 to 37)

```cuda
    __syncthreads();

```

A second barrier: all threads must have read `red[0]` before the same `red` array is reused for the sum
on the next lines, otherwise a fast thread could overwrite `red[0]` while a slow one still needs it.

### Chunk 11 (lines 38 to 43)

```cuda
    float local_sum = 0.0f;
    for (int j = t; j < L; j += blockDim.x) {
        const float e = expf(row[j] - row_max);
        row[j] = e;
        local_sum += e;
    }
```

Step 2, exponentials and the row sum. With the same stride pattern, each thread replaces its entries with
exp(score - row_max) (the numerically stable form) and adds them up. Each thread only touches its own
entries, so no synchronization is needed in this loop. For masked entries, exp(-infinity - max) = 0.

### Chunk 12 (lines 44 to 49)

```cuda
    red[t] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) red[t] += red[t + stride];
        __syncthreads();
    }
```

The same tree reduction, this time adding instead of taking the maximum. `red[0]` ends up holding the
sum of all exponentials of the row.

### Chunk 13 (lines 50 to 53)

```cuda
    const float inv_sum = 1.0f / red[0];

    for (int j = t; j < L; j += blockDim.x) row[j] *= inv_sum;
}
```

Step 3, normalize: every thread multiplies its entries by 1 / sum, so the row adds up to 1. Every thread
reads `red[0]` after the last barrier of the loop, so the value is complete. Line 53 ends the kernel.

### Chunk 14 (lines 54 to 56)

```cuda

// One thread per (i, k): O[i][k] = sum_j P[i][j] * V[j][k].
__global__ void output_naive(const float* P, const float* V, float* O, int num_q, int L, int d) {
```

**Kernel 3, `output_naive`.** One thread computes one output number O[i][k], the weighted sum of column k
of V using row i of P as weights.

### Chunk 15 (lines 57 to 60)

```cuda
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_q || k >= d) return;

```

Same indexing pattern as the scores kernel: row i from y, output column k from x. Threads outside
the num_q x d output return.

### Chunk 16 (lines 61 to 64)

```cuda
    float acc = 0.0f;
    for (int j = 0; j < L; ++j) acc += P[(size_t)i * L + j] * V[(size_t)j * d + k];
    O[(size_t)i * d + k] = acc;
}
```

Loop over all L keys: add P[i][j] * V[j][k]. Then write the result. Line 64 ends the kernel.

### Chunk 17 (lines 65 to 69)

```cuda

// TILE x TILE block computes a TILE x TILE patch of S, staging Q and K tiles in shared memory.
// Ks is padded by one column so threads reading Ks[tx][kk] hit different banks.
__global__ void scores_tiled(const float* Q, const float* K, float* S, int num_q, int L, int d,
                             float scale) {
```

**Kernel 4, `scores_tiled`.** Same job as `scores_naive`, computed in 16 x 16 patches. Each block loads
pieces of Q and K into shared memory once and every thread of the block reuses them. The comment also
explains the padding trick (see chunk 16 and the shared memory notes at the end).

### Chunk 18 (lines 70 to 71)

```cuda
    __shared__ float Qs[TILE][TILE];
    __shared__ float Ks[TILE][TILE + 1];
```

Two shared memory tiles. `Qs` will hold 16 query rows x 16 columns of the d dimension, `Ks` holds 16 key
rows x 16 columns. `Ks` has 17 columns instead of 16 (one unused): this padding avoids bank conflicts,
explained at the end of this file.

### Chunk 19 (lines 72 to 75)

```cuda
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * TILE + ty;
    const int j = blockIdx.x * TILE + tx;
    const int key_row = blockIdx.x * TILE + ty;
```

`tx` and `ty` are the thread position inside the 16 x 16 block. As in the naive kernel, this thread
computes S[i][j] with i from y and j from x. `key_row` is different: it is the key row that this thread
will **load** into the tile. The block covers keys `blockIdx.x * 16` to `+15`; thread (tx, ty) loads key
number `blockIdx.x * 16 + ty`, so the 16 rows of threads load the 16 key rows.

### Chunk 20 (lines 76 to 79)

```cuda

    float acc = 0.0f;
    for (int k0 = 0; k0 < d; k0 += TILE) {
        const int k = k0 + tx;
```

`acc` collects the dot product. The loop walks over the d dimension in steps of 16 (with d = 64: k0 = 0,
16, 32, 48, so 4 steps). In each step, column `k = k0 + tx` is the column this thread loads.

### Chunk 21 (lines 80 to 82)

```cuda
        Qs[ty][tx] = (i < num_q && k < d) ? Q[(size_t)i * d + k] : 0.0f;
        Ks[ty][tx] = (key_row < L && k < d) ? K[(size_t)key_row * d + k] : 0.0f;
        __syncthreads();
```

Every thread loads one number of Q and one number of K into shared memory. Thread (tx, ty) loads
Q[i][k0 + tx] into `Qs[ty][tx]` and K[key_row][k0 + tx] into `Ks[ty][tx]`. Threads with neighbouring tx
read neighbouring addresses, so both loads are coalesced. If the position is outside the matrix (only
when L or d are not multiples of 16), 0 is stored instead, which adds nothing to the dot product.
`__syncthreads()` waits until the whole tile is loaded.

### Chunk 22 (lines 83 to 85)

```cuda
        for (int kk = 0; kk < TILE; ++kk) acc += Qs[ty][kk] * Ks[tx][kk];
        __syncthreads();
    }
```

Each thread adds 16 products from shared memory: `Qs[ty][kk]` is element k0 + kk of query row i, and
`Ks[tx][kk]` is element k0 + kk of key row j (because key j was loaded by the threads with ty equal to
this thread's tx). The second `__syncthreads()` makes sure everybody is done reading before the next
step overwrites the tiles. Line 85 ends the loop.

### Chunk 23 (lines 86 to 88)

```cuda
    if (i < num_q && j < L) S[(size_t)i * L + j] = acc * scale;
}

```

After all steps, `acc` is the full dot product. The thread writes the scaled score if it is inside the
matrix. The bounds check is here, at the end, and not as an early `return` at the top, because every
thread of the block must take part in the loads and reach every `__syncthreads()`. Line 87 ends the
kernel, line 88 is blank.

### Chunk 24 (lines 89 to 90)

```cuda
// TILE x TILE block computes a TILE x TILE patch of O, staging P and V tiles in shared memory.
__global__ void output_tiled(const float* P, const float* V, float* O, int num_q, int L, int d) {
```

**Kernel 5, `output_tiled`.** Same job as `output_naive`: O = P V in 16 x 16 patches, with tiles of P and
V in shared memory.

### Chunk 25 (lines 91 to 95)

```cuda
    __shared__ float Ps[TILE][TILE];
    __shared__ float Vs[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * TILE + ty;
    const int k = blockIdx.x * TILE + tx;
```

Two shared tiles of 16 x 16 floats. This thread computes O[i][k]: row i from y, column k from x. No
padding is needed here (see the end of the file).

### Chunk 26 (lines 96 to 100)

```cuda

    float acc = 0.0f;
    for (int j0 = 0; j0 < L; j0 += TILE) {
        Ps[ty][tx] = (i < num_q && j0 + tx < L) ? P[(size_t)i * L + j0 + tx] : 0.0f;
        Vs[ty][tx] = (j0 + ty < L && k < d) ? V[(size_t)(j0 + ty) * d + k] : 0.0f;
```

`acc` collects the sum. The loop walks over the L keys in steps of 16 (with L = 4096: 256 steps).
Thread (tx, ty) loads P[i][j0 + tx] into `Ps[ty][tx]` (16 consecutive probabilities of row i) and
V[j0 + ty][k] into `Vs[ty][tx]` (16 consecutive columns of value row j0 + ty). Both loads are coalesced.
Out of range positions get 0.

### Chunk 27 (lines 101 to 104)

```cuda
        __syncthreads();
        for (int jj = 0; jj < TILE; ++jj) acc += Ps[ty][jj] * Vs[jj][tx];
        __syncthreads();
    }
```

Wait for the tiles, add 16 products `Ps[ty][jj] * Vs[jj][tx]` = P[i][j0 + jj] * V[j0 + jj][k], and wait
again before the next step overwrites the tiles.

### Chunk 28 (lines 105 to 107)

```cuda
    if (i < num_q && k < d) O[(size_t)i * d + k] = acc;
}

```

Write O[i][k] if it is inside the output. Line 106 ends the kernel, line 107 is blank.

### Chunk 29 (lines 108 to 109)

```cuda
static int blocks_for(int n) { return (n + TILE - 1) / TILE; }

```

`blocks_for(n)` is how many blocks of 16 are needed to cover n items, rounded up:
(n + 15) / 16 in integer division. For n = 4096 it is 256, for n = 10 it is 1. `static` keeps it private
to this file. Line 109 is blank.

### Chunk 30 (lines 110 to 112)

```cuda
void attention_naive(const float* Q, const float* K, const float* V, float* S, float* O,
                     int num_q, int L, int d, float scale, bool causal) {
    const dim3 block(TILE, TILE);
```

`attention_naive`, called from the CPU. `dim3 block(TILE, TILE)` describes a 16 x 16 block of threads.

### Chunk 31 (lines 113 to 115)

```cuda
    scores_naive<<<dim3(blocks_for(L), blocks_for(num_q)), block>>>(Q, K, S, num_q, L, d, scale,
                                                                     causal);
    CUDA_CHECK(cudaGetLastError());
```

Launch the scores kernel. The `<<<grid, block>>>` syntax is CUDA's launch syntax: the grid has
`blocks_for(L)` blocks in x (one column of blocks per 16 keys) and `blocks_for(num_q)` in y (per 16
queries). The launch is asynchronous: the CPU continues immediately. `cudaGetLastError()` catches a bad
launch configuration right away.

### Chunk 32 (lines 116 to 117)

```cuda
    softmax_rows<<<num_q, SOFTMAX_THREADS>>>(S, L);
    CUDA_CHECK(cudaGetLastError());
```

Launch the softmax: `num_q` blocks (one per row) of `SOFTMAX_THREADS` = 256 threads. Kernels launched on
the same stream run in order, so the softmax only starts after all scores are written.

### Chunk 33 (lines 118 to 121)

```cuda
    output_naive<<<dim3(blocks_for(d), blocks_for(num_q)), block>>>(S, V, O, num_q, L, d);
    CUDA_CHECK(cudaGetLastError());
}

```

Launch the output kernel with a grid of `blocks_for(d)` x `blocks_for(num_q)` blocks. It reads the
probabilities from S. Line 120 ends the function, line 121 is blank.

### Chunk 34 (lines 122 to 124)

```cuda
void attention_tiled(const float* Q, const float* K, const float* V, float* S, float* O,
                     int num_q, int L, int d, float scale) {
    const dim3 block(TILE, TILE);
```

`attention_tiled` has the same structure, without the causal flag.

### Chunk 35 (lines 125 to 131)

```cuda
    scores_tiled<<<dim3(blocks_for(L), blocks_for(num_q)), block>>>(Q, K, S, num_q, L, d, scale);
    CUDA_CHECK(cudaGetLastError());
    softmax_rows<<<num_q, SOFTMAX_THREADS>>>(S, L);
    CUDA_CHECK(cudaGetLastError());
    output_tiled<<<dim3(blocks_for(d), blocks_for(num_q)), block>>>(S, V, O, num_q, L, d);
    CUDA_CHECK(cudaGetLastError());
}
```

Launch `scores_tiled`, the shared `softmax_rows`, and `output_tiled`, each followed by an error check.
The grid sizes are the same as for the naive version, since each thread still computes one score or one
output number.

## Kernel summaries

### `scores_naive`
* **One thread:** computes one score S[i][j] (a dot product of length d), or writes -infinity if masked.
* **Indexing:** j = blockIdx.x * 16 + threadIdx.x, i = blockIdx.y * 16 + threadIdx.y.
* **Launch for L = 4096:** 16 x 16 = 256 threads per block, grid 256 x 256 = 65,536 blocks,
  16.8 million threads (one per score).
* **Shared memory:** none. Each thread reads 2 d = 128 floats from global memory.
* **Memory pattern:** the 16 threads of a half warp have the same i, so they read the same Q element
  (one broadcast), but different j, so they read K elements that are d = 64 floats apart (not coalesced).
  This is the main reason the naive version is slow.

### `softmax_rows`
* **One thread:** handles every 256th entry of one row (L / 256 = 16 entries for L = 4096), and takes part
  in the two reductions.
* **Indexing:** row = blockIdx.x, thread t = threadIdx.x handles entries t, t + 256, t + 512, ...
* **Launch for L = 4096:** 4096 blocks (one per row) of 256 threads.
* **Shared memory:** `red`, 256 floats (1 KB), one slot per thread, used for the max and then the sum.
  Shared memory is needed because threads must exchange their partial results, and only threads of the
  same block can do that, through shared memory and `__syncthreads()`.

### `output_naive`
* **One thread:** computes one output number O[i][k] (a sum over L terms).
* **Indexing:** k = blockIdx.x * 16 + threadIdx.x, i = blockIdx.y * 16 + threadIdx.y.
* **Launch for L = 4096, d = 64:** grid 4 x 256 = 1,024 blocks of 256 threads, 262,144 threads (= L x d).
* **Shared memory:** none. Each thread reads 2 L = 8192 floats from global memory.

### `scores_tiled`
* **One thread:** computes one score S[i][j], but loads only 2 floats per step (4 steps for d = 64, so 8
  loads instead of 128) and reads the rest from shared memory.
* **Indexing:** like the naive kernel for the output position; for loading, thread (tx, ty) loads
  Q[i][k0 + tx] and K[blockIdx.x * 16 + ty][k0 + tx].
* **Launch for L = 4096:** the same as `scores_naive` (256 x 256 blocks of 16 x 16 threads).
* **Shared memory:** `Qs` (16 x 16 floats, 1 KB) and `Ks` (16 x 17 floats, 1088 bytes). Each loaded value
  is used by 16 threads, so global memory traffic drops by a factor of 16, and all loads are coalesced.
* **Why the padding:** shared memory is split into 32 banks; addresses that are 32 floats apart fall in
  the same bank, and two threads of a warp reading different addresses in one bank must wait for each
  other. Threads with tx = 0, 1, 2, ... read `Ks[tx][kk]`. With 16 columns those addresses are 16 floats
  apart, so only 2 different banks are used and 16 threads queue on them (an 8-way conflict). With 17
  columns they are 17 floats apart and fall in 16 different banks, with no conflict.

### `output_tiled`
* **One thread:** computes one output O[i][k], loading 2 floats per step (256 steps for L = 4096) instead
  of 2 per key.
* **Indexing:** k = blockIdx.x * 16 + tx, i = blockIdx.y * 16 + ty; it loads P[i][j0 + tx] and V[j0 + ty][k].
* **Launch for L = 4096, d = 64:** the same as `output_naive` (4 x 256 blocks of 16 x 16 threads).
* **Shared memory:** `Ps` and `Vs`, 16 x 16 floats each (2 KB in total). Each value is reused 16 times. No
  padding is needed: `Ps[ty][jj]` is the same address for a whole row of threads (a broadcast) and
  `Vs[jj][tx]` reads 16 consecutive floats (16 different banks).

## Memory used on the GPU

S is L x L floats: 64 MB for L = 4096 and 256 MB for L = 8192. Q, K, V and O are only 1 MB each at
L = 4096, d = 64. The L x L matrix is why attention memory grows with the square of the sequence length,
and why fused kernels such as FlashAttention avoid storing it (see the README, future work).

## Questions the professor might ask

1. **Why is the tiled version faster if it does the same arithmetic?**
   Both versions do the same 4 L^2 d operations, but the naive kernels are limited by global memory
   traffic. Tiling reuses each loaded value 16 times from shared memory and makes the loads coalesced,
   so far fewer bytes move through the slow memory.
2. **Why does the softmax need `__syncthreads()` but the scores kernel does not?**
   In the naive scores kernel each thread works alone. In the softmax, threads exchange partial results
   through shared memory, so they must wait until the others have written before reading.
3. **What happens if some threads of a block return early in the tiled kernel?**
   `__syncthreads()` would wait for threads that never arrive, which is undefined behaviour and can hang
   the GPU. That is why the tiled kernels keep every thread in the loop and only check bounds at the end.
4. **Why one block per row in the softmax?**
   A row needs a max and a sum over all its entries. Keeping the whole row in one block lets the
   reduction use shared memory and `__syncthreads()`; spreading a row over blocks would need slower
   global memory communication or extra kernel launches.
5. **What would a fused (FlashAttention style) kernel change?**
   It would compute scores, softmax and output for a tile of queries without ever writing S to global
   memory, using a running max and sum (online softmax). That saves the L x L memory and most of the traffic.
