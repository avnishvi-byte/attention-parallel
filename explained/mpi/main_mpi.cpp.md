# mpi/main_mpi.cpp

**What this file is for:** version 4, **mpi_gpu**. Several MPI processes (ranks) each drive one GPU and
together compute attention for L tokens. It reuses the tiled kernels from `gpu/kernels.cu`.

**Build:** `make mpi` (compiled with `mpicxx`, linked with `kernels.o` and `-lcudart`).
**Run:** `mpirun -np 4 --map-by ppr:2:node ./bin/mpi_gpu --L 8192 --csv results/results.csv`

## What each rank owns

With P ranks, rank r owns the query rows **[r L / P, (r + 1) L / P)**. For L = 8192 and P = 4:

| rank | query rows | generates rows of Q, K, V | after Allgather it holds |
| --- | --- | --- | --- |
| 0 | 0 to 2047 | 0 to 2047 | all 8192 rows of K and V |
| 1 | 2048 to 4095 | 2048 to 4095 | all 8192 rows of K and V |
| 2 | 4096 to 6143 | 4096 to 6143 | all 8192 rows of K and V |
| 3 | 6144 to 8191 | 6144 to 8191 | all 8192 rows of K and V |

Every query row needs **all** keys and values (every word attends to every word), so K and V must be
complete on every rank, while Q and O stay split. This is like molecular dynamics with spatial
decomposition: each processor owns some atoms but needs the positions of the atoms they interact with.
Here every token interacts with every token, so every rank needs everything.

## What MPI_Allgather sends and receives

`MPI_Allgather(sendbuf, count, ..., recvbuf, count, ...)`: every rank sends its own `count` floats, and
every rank receives the pieces of all ranks, stored one after another in rank order. Here each rank sends
its `L / P x d` block of K (for L = 8192, P = 4, d = 64: 131,072 floats = 512 KB) and receives the full
`L x d` matrix (2 MB). The same is done for V. Because rank r's block lands at position r in the receive
buffer, and rank r owns rows r L / P onwards, the gathered matrix is exactly K in the right row order.
Each rank receives (P - 1) / P of each matrix from the others, which is where the performance model's
`bytes(P) = 2 L d 4 (P - 1) / P` comes from.

## Why barriers before timing

Ranks reach a given line at slightly different times. If rank 0 started its clock while rank 3 was still
busy with the previous step, rank 0 would measure time spent waiting for rank 3 as communication or compute.
`MPI_Barrier` lines all ranks up first, so every rank starts the clock at (almost) the same moment, and the
reported time is the **maximum over ranks**: the job is only done when the slowest rank is done.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 7)

```cpp
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

```

`<mpi.h>` declares the MPI functions. The standard headers give `std::max`, `std::sqrt`, `fprintf` and
`std::vector`.

### Chunk 2 (lines 8 to 14)

```cpp
#include "args.h"
#include "check.h"
#include "csv.h"
#include "data.h"
#include "kernels.h"
#include "timer.h"

```

The shared project headers and `kernels.h`, which declares `attention_tiled`, `TILE` and `CUDA_CHECK`.
`demo.h` and `io.h` are not needed, since the demo and GPT-2 options are not supported here.

### Chunk 3 (lines 15 to 20)

```cpp
static double max_over_ranks(double value) {
    double result = 0.0;
    MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return result;
}

```

`max_over_ranks` takes one number from every rank and returns the largest to every rank.
`MPI_Allreduce` combines values from all ranks with an operation (`MPI_MAX`) and gives the result to
all ranks. `MPI_COMM_WORLD` means "all ranks of this program".

### Chunk 4 (lines 21 to 23)

```cpp
static int local_rank() {
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
```

`local_rank` finds this rank's number **within its node**, which is needed to pick a GPU. `MPI_Comm_split_type`
with `MPI_COMM_TYPE_SHARED` splits all ranks into groups that share memory, which means one group per node.

### Chunk 5 (lines 24 to 29)

```cpp
    int rank = 0;
    MPI_Comm_rank(node_comm, &rank);
    MPI_Comm_free(&node_comm);
    return rank;
}

```

The rank number inside the node group is the local rank (0 or 1 on a node with 2 ranks). The temporary
group is freed and the number returned. Line 29 is blank.

### Chunk 6 (lines 30 to 35)

```cpp
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

```

`MPI_Init` starts MPI; it must come before any other MPI call. `rank` is this process's number (0 to P - 1)
and `P` the total number of processes, both in `MPI_COMM_WORLD`.

### Chunk 7 (lines 36 to 37)

```cpp
    const Args args = parse_args(argc, argv);
    const int L = args.L, d = args.d;
```

Every rank reads the same command line itself.

### Chunk 8 (lines 38 to 43)

```cpp
    if (args.demo || args.causal || !args.load.empty() || !args.dump_probs.empty()) {
        if (rank == 0)
            fprintf(stderr, "--demo, --causal, --load and --dump-probs are not available in mpi_gpu\n");
        MPI_Finalize();
        return 1;
    }
```

The demo, causal mask and GPT-2 options are not part of this version, so they are rejected. Only rank 0
prints, to avoid P copies of the same message. Every rank calls `MPI_Finalize` before leaving, which ends
MPI cleanly.

### Chunk 9 (lines 44 to 51)

```cpp
    if (L % P != 0 || L % TILE != 0) {
        if (rank == 0)
            fprintf(stderr, "error: L=%d must be divisible by the number of ranks (%d) and by TILE (%d)\n",
                    L, P, TILE);
        MPI_Finalize();
        return 1;
    }

```

The split must be exact: L must be divisible by P (equal blocks of rows for every rank) and by TILE = 16
(whole tiles). If not, rank 0 prints a clear error and all ranks stop. Line 51 is blank.

### Chunk 10 (lines 52 to 56)

```cpp
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    const int device = local_rank() % device_count;
    CUDA_CHECK(cudaSetDevice(device));

```

Choosing the GPU: count the GPUs this process can see and use `local rank % device count`. On a node with
2 GPUs and 2 ranks, local rank 0 uses GPU 0 and local rank 1 uses GPU 1. The modulo keeps it working if
there are more ranks than GPUs (they would then share a GPU). `cudaSetDevice` makes every later CUDA call
of this process use that GPU. Line 56 is blank.

### Chunk 11 (lines 57 to 61)

```cpp
    const int rows = L / P;
    const int row0 = rank * rows;
    const size_t local_n = static_cast<size_t>(rows) * d;
    const size_t full_n = static_cast<size_t>(L) * d;

```

`rows = L / P` is how many query rows this rank owns, starting at global row `row0 = rank * rows`.
`local_n` is the number of floats in this rank's slice of a matrix, `full_n` in the whole matrix.

### Chunk 12 (lines 62 to 64)

```cpp
    // Each rank generates only its own rows of Q, K and V.
    std::vector<float> Q(local_n), K_local(local_n), V_local(local_n), O(local_n);
    std::vector<float> K(full_n), V(full_n);
```

Host buffers: this rank's slices of Q, K, V and O (`local_n` floats each), and full size K and V
(`full_n` floats) that the Allgather will fill.

### Chunk 13 (lines 65 to 70)

```cpp
    fill_rows(Q.data(), MAT_Q, row0, rows, d, args.seed);
    fill_rows(K_local.data(), MAT_K, row0, rows, d, args.seed);
    fill_rows(V_local.data(), MAT_V, row0, rows, d, args.seed);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    const int count = static_cast<int>(local_n);

```

Each rank generates **only its own rows** of Q, K and V, starting at the global row `row0`. Because the
generator depends only on (matrix, row, column, seed), these are exactly the rows a single process would
create. `count` is the number of floats each rank contributes to the Allgather, as an `int` because that is
the type MPI expects.

### Chunk 14 (lines 71 to 75)

```cpp
    auto allgather_kv = [&]() {
        MPI_Allgather(K_local.data(), count, MPI_FLOAT, K.data(), count, MPI_FLOAT, MPI_COMM_WORLD);
        MPI_Allgather(V_local.data(), count, MPI_FLOAT, V.data(), count, MPI_FLOAT, MPI_COMM_WORLD);
    };

```

A lambda that performs the communication step: gather all ranks' K slices into the full `K` on every rank,
then the same for V. The arguments are: what I send (`K_local`, `count` floats), where I receive (`K`,
`count` floats from each rank), and the group of ranks. Line 75 is blank.

### Chunk 15 (lines 76 to 79)

```cpp
    for (int w = 0; w < 2; ++w) allgather_kv();
    std::vector<double> comm_times;
    for (int r = 0; r < args.reps; ++r) {
        MPI_Barrier(MPI_COMM_WORLD);
```

Two warm-up Allgathers (the first one may set up connections and buffers), then `--reps` timed ones.
Each timed one starts with `MPI_Barrier`, so all ranks begin together.

### Chunk 16 (lines 80 to 84)

```cpp
        const double t0 = MPI_Wtime();
        allgather_kv();
        comm_times.push_back((MPI_Wtime() - t0) * 1e3);
    }

```

`MPI_Wtime()` returns wall clock seconds. The time for the two Allgathers is stored in milliseconds. When the
loop ends, every rank has the complete K and V. Line 84 is blank.

### Chunk 17 (lines 85 to 91)

```cpp
    float *dQ, *dK, *dV, *dS, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, local_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dO, local_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dK, full_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dV, full_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dS, static_cast<size_t>(rows) * L * sizeof(float)));

```

GPU memory. Q, O and S are only this rank's part: `rows x d` and `rows x L` (for L = 8192 and P = 4,
S is 2048 x 8192 floats = 64 MB instead of 256 MB). K and V are full size, because every query needs every key.

### Chunk 18 (lines 92 to 98)

```cpp
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    CUDA_CHECK(cudaMemcpy(dQ, Q.data(), local_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, K.data(), full_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, V.data(), full_n * sizeof(float), cudaMemcpyHostToDevice));
    const double h2d_ms = (MPI_Wtime() - t0) * 1e3;

```

Copy this rank's Q and the full K and V to its GPU, timed with `MPI_Wtime` after a barrier. `cudaMemcpy`
from host to device returns when the copy is complete, so a CPU timer is accurate here.

### Chunk 19 (lines 99 to 101)

```cpp
    for (int w = 0; w < 2; ++w) attention_tiled(dQ, dK, dV, dS, dO, rows, L, d, scale);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> compute_times;
```

Two warm-up runs of the tiled attention on this rank's `rows` queries against all `L` keys, then wait for
the GPU to finish.

### Chunk 20 (lines 102 to 109)

```cpp
    for (int r = 0; r < args.reps; ++r) {
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        attention_tiled(dQ, dK, dV, dS, dO, rows, L, d, scale);
        CUDA_CHECK(cudaDeviceSynchronize());
        compute_times.push_back((MPI_Wtime() - t0) * 1e3);
    }

```

The timed compute runs: barrier, start the clock, launch the three kernels, wait for the GPU with
`cudaDeviceSynchronize` (kernel launches are asynchronous, so without this the clock would stop too early),
stop the clock. Line 109 is blank.

### Chunk 21 (lines 110 to 113)

```cpp
    CUDA_CHECK(cudaMemcpy(O.data(), dO, local_n * sizeof(float), cudaMemcpyDeviceToHost));
    const int n_check = L <= FULL_CHECK_MAX_L ? rows : std::max(1, args.check_rows / P);
    const std::vector<int> check = sample_rows(rows, n_check, args.seed + rank);
    const float local_err = check_output(Q.data(), K.data(), V.data(), O.data(), L, d, scale, check);
```

Copy this rank's output rows back. Choose rows to check: all own rows when L is up to 2048, otherwise
`check_rows / P` random own rows (at least 1), so the total over all ranks stays near `--check-rows`. The
seed includes the rank so ranks pick different rows. `check_output` compares them with the reference,
using this rank's Q and O (local row numbers) and the gathered full K and V.

### Chunk 22 (lines 114 to 116)

```cpp
    float err = 0.0f;
    MPI_Allreduce(&local_err, &err, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);

```

Combine the errors: `MPI_Allreduce` with `MPI_MAX` gives every rank the worst error of all ranks, so the
PASS/FAIL decision covers the whole output. Line 116 is blank.

### Chunk 23 (lines 117 to 120)

```cpp
    const double comm_ms = max_over_ranks(median(comm_times));
    const double compute_ms = max_over_ranks(median(compute_times));
    const double h2d_max = max_over_ranks(h2d_ms);

```

Each rank reduces its timings to a median, and `max_over_ranks` takes the slowest rank's value, because the
whole computation is only finished when the slowest rank is. Line 120 is blank.

### Chunk 24 (lines 121 to 125)

```cpp
    if (rank == 0) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        printf("Ranks: %d, device on rank 0: %s\n", P, prop.name);

```

Only rank 0 reports, so the CSV gets one line per run, not P lines. It prints the GPU model as a record of
which hardware was used.

### Chunk 25 (lines 126 to 130)

```cpp
        ResultRow row;
        row.version = "mpi_gpu";
        row.L = L;
        row.d = d;
        row.workers = P;
```

Fill the result row: `workers` is the number of GPUs (ranks).

### Chunk 26 (lines 131 to 135)

```cpp
        row.comm_ms = comm_ms;
        row.compute_ms = compute_ms;
        row.time_ms = comm_ms + compute_ms;
        row.h2d_ms = h2d_max;
        row.gflops = attention_gflops(L, d, row.time_ms);
```

`comm_ms` and `compute_ms` are stored separately, as the project requires, and the total time is their sum
(the host to device copy is reported separately in `h2d_ms`, not added). GFLOP/s is computed from the total
time, so it includes the cost of communication.

### Chunk 27 (lines 136 to 141)

```cpp
        row.max_abs_err = err;
        row.status = status_of(err);
        print_result(row);
        append_csv(args.csv, row);
    }

```

Error, PASS/FAIL, print, and append to the CSV. Line 140 closes the `if`, line 141 is blank.

### Chunk 28 (lines 142 to 149)

```cpp
    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dO));
    MPI_Finalize();
    return err < TOLERANCE ? 0 : 1;
}
```

Every rank frees its GPU memory and calls `MPI_Finalize`. The exit code is 0 for PASS and 1 for FAIL on
every rank, since every rank knows the combined error.

## Questions the professor might ask

1. **Why Allgather and not having each rank generate all of K and V itself?**
   Generating everything would hide the communication cost, which is the point of the multi-GPU
   experiment. In a real model, K and V of different tokens are produced on different GPUs and must be
   exchanged, just like here.
2. **Why does the speedup fall short of ideal?**
   Compute time drops like 1 / P, but every rank still receives (P - 1) / P of K and V, so communication
   does not shrink and even grows with P. At P = 4 the run also crosses the network between two nodes,
   which is slower than communication inside one node.
3. **Why is K gathered through host memory and not GPU to GPU?**
   Plain MPI works on host memory and is available everywhere. CUDA-aware MPI or NCCL could send directly
   between GPUs; that is listed as future work.
4. **What would ring passing with MPI_Sendrecv change?**
   Instead of every rank holding all of K and V, blocks would travel around a ring, and each rank would
   compute with one block while receiving the next. Memory per rank would stay at L / P rows, and
   communication would overlap with compute.
5. **Why report the maximum over ranks?**
   The answer is only complete when every rank is done, so the slowest rank decides the time to solution.
