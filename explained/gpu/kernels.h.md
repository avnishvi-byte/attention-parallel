# gpu/kernels.h

**What this file is for:** the interface between the CUDA kernels (in `kernels.cu`) and the programs that
use them (`main_gpu.cu` and `mpi/main_mpi.cpp`). It also defines the `CUDA_CHECK` error macro and the
two tuning constants.

**Used by:** `gpu/kernels.cu`, `gpu/main_gpu.cu`, `mpi/main_mpi.cpp`. Because `main_mpi.cpp` is compiled
by `mpicxx` (not `nvcc`), this header contains only normal C++ declarations, no CUDA kernel syntax.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 7)

```cpp
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

```

`#pragma once`, then `<cuda_runtime.h>` which declares the CUDA runtime API (`cudaMalloc`,
`cudaMemcpy`, `cudaError_t`, ...). `<cstdio>` and `<cstdlib>` are for `fprintf` and `exit` used by the
macro below.

### Chunk 2 (lines 8 to 10)

```cpp
#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err_ = (call);                                                        \
```

`CUDA_CHECK(call)` wraps any CUDA runtime call. Almost every CUDA function returns an error code instead
of throwing an exception, and ignoring it can hide problems until much later. The macro runs the call
once and stores its result in `err_`. The `do { ... } while (0)` wrapper is a standard trick that makes
the macro behave like one statement, so it works correctly after an `if` without braces. The backslashes
at the end of the lines continue the macro onto the next line.

### Chunk 3 (lines 11 to 16)

```cpp
        if (err_ != cudaSuccess) {                                                        \
            fprintf(stderr, "CUDA error \"%s\" at %s:%d\n", cudaGetErrorString(err_),     \
                    __FILE__, __LINE__);                                                  \
            exit(1);                                                                      \
        }                                                                                 \
    } while (0)
```

If the result is not `cudaSuccess`, print the readable error text (`cudaGetErrorString`), the source
file (`__FILE__`) and line number (`__LINE__`) where the macro was used, and stop the program with exit
code 1. Because it is a macro, `__FILE__` and `__LINE__` are the location of the call, not of this header,
which is exactly what is needed to find the problem.

### Chunk 4 (lines 17 to 20)

```cpp

constexpr int TILE = 16;
constexpr int SOFTMAX_THREADS = 256;

```

`TILE = 16`: the side of the square tiles in the tiled kernels, and also the block size (16 x 16 = 256
threads) of the 2D kernels. 16 x 16 floats is 1 KB of shared memory per tile, small enough for many
blocks to run on each multiprocessor at the same time. `SOFTMAX_THREADS = 256` is the number of threads
per block in the softmax kernel. It must be a power of two for the tree reduction to work.

### Chunk 5 (lines 21 to 23)

```cpp
// All pointers are device pointers. Q and O have num_q rows, K and V have L rows,
// S is num_q x L scratch space that holds the probabilities P when the call returns.
// causal (naive only) masks keys j > i, with i counted from the first row of Q.
```

The comment documents the conventions for both functions: every pointer points to GPU memory; Q and O
have `num_q` rows (all L rows on one GPU, or this rank's L / P rows in MPI), K and V always have all L
rows; S is a `num_q x L` scratch matrix that holds the probabilities when the call returns (which is what
`--dump-probs` saves). The causal mask counts rows from the first row of Q, which is why it is only used
in the single GPU program.

### Chunk 6 (lines 24 to 27)

```cpp
void attention_naive(const float* Q, const float* K, const float* V, float* S, float* O,
                     int num_q, int L, int d, float scale, bool causal);
void attention_tiled(const float* Q, const float* K, const float* V, float* S, float* O,
                     int num_q, int L, int d, float scale);
```

The two functions the rest of the code calls. Each launches three kernels (scores, softmax, output).
`attention_naive` has the extra `causal` flag. The kernels themselves are not declared here because
only `kernels.cu` needs to know about them.

## Questions the professor might ask

1. **Why is error checking a macro and not a function?**
   A macro can capture `__FILE__` and `__LINE__` at the place it is used, so the message points straight
   to the failing call.
2. **Do kernel launches return an error code?**
   No. A launch with a bad configuration only sets an internal error flag, which is why `kernels.cu`
   calls `CUDA_CHECK(cudaGetLastError())` after every launch.
3. **Why 16 and not 32 for TILE?**
   32 x 32 = 1024 threads is the maximum block size and leaves less room for several blocks per
   multiprocessor. 16 x 16 = 256 threads is a common, safe choice, and the project description fixes it.
4. **Why pass both num_q and L?**
   So the same kernels work for one GPU (num_q = L) and for MPI, where each rank computes only its own
   L / P query rows against all L keys.
