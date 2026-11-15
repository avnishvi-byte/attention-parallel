# cpu/attention_omp.cpp

**What this file is for:** version 1, **cpu_omp**. It computes attention on the CPU with OpenMP, one query
row at a time, with the rows spread over threads. It is the simplest version and serves as the baseline
for speed. It also supports `--demo` (the 4-word example) and `--causal` (the GPT-2 style mask).

**Build:** `make cpu` creates `bin/cpu_omp` (compiled with `g++ -fopenmp`).
**Run:** `OMP_NUM_THREADS=8 ./bin/cpu_omp --L 2048 --reps 10 --csv results/results.csv`

**How the work is split:** query row i needs Q[i] and all of K and V, and writes only O[i]. Rows never
write to the same memory, so rows can be computed in parallel with no locks. OpenMP gives each thread a
block of consecutive rows. This is the shared memory version of "one atom per worker" in molecular dynamics.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 6)

```cpp
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <vector>

```

`<omp.h>` gives the OpenMP functions (`omp_get_max_threads`, `omp_get_thread_num`, `omp_get_wtime`).
`<cmath>` gives `std::exp`, `std::fmax`, `std::sqrt` and `INFINITY`, `<cstdio>` gives `fprintf`,
`<vector>` gives `std::vector`.

### Chunk 2 (lines 7 to 13)

```cpp
#include "args.h"
#include "check.h"
#include "csv.h"
#include "data.h"
#include "demo.h"
#include "timer.h"

```

The project's own headers from `common/`: command line options, correctness check, CSV output, input
generator, 4-word demo, and timing helpers. The Makefile passes `-Icommon` so the compiler finds them.

### Chunk 3 (lines 14 to 17)

```cpp
// Each thread handles whole query rows; scratch gives every thread its own row of scores.
// With causal, row i only attends to keys 0..i and the masked probabilities are zero.
static void attention_omp(const float* Q, const float* K, const float* V, float* O, float* P_out,
                          int L, int d, float scale, bool causal) {
```

The comment summarizes the design. `attention_omp` takes Q, K, V (each L x d, row-major), writes the
output O (L x d), and optionally the probability matrix `P_out` (L x L; only the demo asks for it,
everyone else passes `nullptr`). `scale` is 1 / sqrt(d), `causal` turns on the mask. `static` means the
function is only visible inside this file.

### Chunk 4 (lines 18 to 19)

```cpp
    std::vector<float> scratch(static_cast<size_t>(omp_get_max_threads()) * L);

```

Every thread needs a private array of L scores for the row it is working on. Instead of allocating one
per row (slow), one big array of `threads x L` floats is allocated once, and thread t uses the slice
starting at `t * L`. If two threads shared one array they would overwrite each other's scores.

### Chunk 5 (lines 20 to 21)

```cpp
#pragma omp parallel for schedule(static)
    for (int i = 0; i < L; ++i) {
```

`#pragma omp parallel for` is the one line that makes this parallel: it starts a team of threads and
splits the iterations of the next `for` loop among them. `schedule(static)` gives each thread one
contiguous block of rows of equal size (with 16 threads and L = 2048, thread 0 gets rows 0 to 127,
thread 1 gets 128 to 255, and so on). Static is the right choice because every row costs the same work.
Variables declared inside the loop (`s`, `q`, `row_max`, ...) are automatically private to each thread.

### Chunk 6 (lines 22 to 25)

```cpp
        float* s = scratch.data() + static_cast<size_t>(omp_get_thread_num()) * L;
        const float* q = Q + static_cast<size_t>(i) * d;
        const int num_keys = causal ? i + 1 : L;

```

`s` points to this thread's slice of the scratch array (`omp_get_thread_num()` is 0, 1, 2, ...). `q`
points to query row i. `num_keys` is how many keys row i may look at: all L normally, or only keys
0 to i with the causal mask (a word cannot look at words that come after it).

### Chunk 7 (lines 26 to 28)

```cpp
        float row_max = -INFINITY;
        for (int j = 0; j < num_keys; ++j) {
            const float* kj = K + static_cast<size_t>(j) * d;
```

Pass 1, the scores. `row_max` starts at minus infinity. For each allowed key j, `kj` points to key row j.

### Chunk 8 (lines 29 to 33)

```cpp
            float dot = 0.0f;
            for (int k = 0; k < d; ++k) dot += q[k] * kj[k];
            s[j] = dot * scale;
            row_max = std::fmax(row_max, s[j]);
        }
```

The dot product of q and key j, multiplied by 1 / sqrt(d), stored in `s[j]`, while keeping track of the
largest score. Dividing by sqrt(d) keeps the scores from growing with d, which would make the softmax
too "peaked". Line 33 ends the key loop, line 34 below is blank.

### Chunk 9 (lines 34 to 40)

```cpp

        float sum = 0.0f;
        for (int j = 0; j < num_keys; ++j) {
            s[j] = std::exp(s[j] - row_max);
            sum += s[j];
        }
        const float inv_sum = 1.0f / sum;
```

Pass 2, the stable softmax. Each score becomes exp(score - row_max), so the largest is exp(0) = 1 and
nothing overflows, and the total goes into `sum`. `inv_sum` is computed once so that the next loop can
multiply instead of divide (multiplication is faster).

### Chunk 10 (lines 41 to 43)

```cpp

        float* o = O + static_cast<size_t>(i) * d;
        for (int k = 0; k < d; ++k) o[k] = 0.0f;
```

Pass 3, the output. `o` points to output row i, which is set to zero before adding to it.

### Chunk 11 (lines 44 to 46)

```cpp
        for (int j = 0; j < num_keys; ++j) {
            const float p = s[j] * inv_sum;
            if (P_out) P_out[static_cast<size_t>(i) * L + j] = p;
```

For each key j: `p` is the final probability (the share of attention row i gives to key j). If the caller
asked for the probabilities (`P_out` is not null), store p at row i, column j of the L x L matrix.

### Chunk 12 (lines 47 to 49)

```cpp
            const float* vj = V + static_cast<size_t>(j) * d;
            for (int k = 0; k < d; ++k) o[k] += p * vj[k];
        }
```

Add `p * V[j]` to the output row: O[i] is the weighted average of the value rows, with the
probabilities as weights. Looping over j outside and k inside reads V[j] in memory order, which is
cache friendly. Line 49 ends the key loop.

### Chunk 13 (lines 50 to 53)

```cpp
        if (P_out)
            for (int j = num_keys; j < L; ++j) P_out[static_cast<size_t>(i) * L + j] = 0.0f;
    }
}
```

In causal mode the masked probabilities (keys j > i) were never written, so they are set to exactly 0
for the demo printout. Line 52 ends the row loop (and the parallel region, where all threads wait for
each other), line 53 ends the function.

### Chunk 14 (lines 54 to 59)

```cpp

static int run_demo(bool causal) {
    std::vector<float> P(DEMO_L * DEMO_L), O(DEMO_L * DEMO_D);
    attention_omp(DEMO_X, DEMO_X, DEMO_X, O.data(), P.data(), DEMO_L, DEMO_D, 1.0f, causal);
    return report_demo(P.data(), O.data()) ? 0 : 1;
}
```

`run_demo` runs the 4-word example: P is 4 x 4, O is 4 x 2, and Q = K = V = `DEMO_X` with scale 1.0 (no
1 / sqrt(d) in the demo). The real `attention_omp` is used, then `report_demo` prints the tables and
checks the "it" row. It returns 0 (success) on PASS and 1 on FAIL.

### Chunk 15 (lines 60 to 62)

```cpp

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
```

`main` starts by reading the command line into `args`.

### Chunk 16 (lines 63 to 67)

```cpp
    if (!args.load.empty() || !args.dump_probs.empty()) {
        fprintf(stderr, "--load and --dump-probs are only available in gpu_attention --kernel naive\n");
        return 1;
    }
    if (args.demo) return run_demo(args.causal);
```

`--load` and `--dump-probs` belong to the GPU program only, so they are rejected with a clear message.
With `--demo` the program runs the example and stops.

### Chunk 17 (lines 68 to 71)

```cpp

    const int L = args.L, d = args.d;
    const size_t n = static_cast<size_t>(L) * d;
    std::vector<float> Q(n), K(n), V(n), O(n);
```

Benchmark mode. `n = L * d` is the number of floats in each matrix (64-bit `size_t` so it cannot
overflow), and the four matrices are allocated.

### Chunk 18 (lines 72 to 75)

```cpp
    fill_rows(Q.data(), MAT_Q, 0, L, d, args.seed);
    fill_rows(K.data(), MAT_K, 0, L, d, args.seed);
    fill_rows(V.data(), MAT_V, 0, L, d, args.seed);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
```

Fill Q, K and V with the deterministic generator, all rows from 0 to L - 1. Compute the scale
1 / sqrt(d) (1/8 for d = 64).

### Chunk 19 (lines 76 to 79)

```cpp

    std::vector<double> times;
    for (int r = 0; r < args.reps; ++r) {
        const double t0 = omp_get_wtime();
```

Timing loop: `omp_get_wtime()` returns the wall clock time in seconds as a double. One time stamp is
taken before each run.

### Chunk 20 (lines 80 to 83)

```cpp
        attention_omp(Q.data(), K.data(), V.data(), O.data(), nullptr, L, d, scale, args.causal);
        times.push_back((omp_get_wtime() - t0) * 1e3);
    }
    const double ms = median(times);
```

Run attention without asking for P (`nullptr`), convert the elapsed time to milliseconds (`* 1e3`)
and store it. After all reps, the median is the reported time.

### Chunk 21 (lines 84 to 87)

```cpp

    const std::vector<int> rows = pick_check_rows(L, args.check_rows, args.seed);
    const float err =
        check_output(Q.data(), K.data(), V.data(), O.data(), L, d, scale, rows, args.causal);
```

Correctness: choose which rows to check (all rows when L is up to 2048), compare O with the double
precision reference, and get the largest error. The causal flag is passed so the reference uses the
same mask.

### Chunk 22 (lines 88 to 93)

```cpp

    ResultRow row;
    row.version = "cpu_omp";
    row.L = L;
    row.d = d;
    row.workers = omp_get_max_threads();
```

Fill the result row. `workers` is the number of OpenMP threads, which comes from the
`OMP_NUM_THREADS` environment variable set in the job script.

### Chunk 23 (lines 94 to 98)

```cpp
    row.time_ms = ms;
    row.compute_ms = ms;
    row.gflops = attention_gflops(L, d, ms);
    row.max_abs_err = err;
    row.status = status_of(err);
```

The CPU version has no communication and no host to device copy, so `time_ms` and `compute_ms` are the
same and the other timing fields stay 0. Then GFLOP/s, the error and PASS/FAIL.

### Chunk 24 (lines 99 to 102)

```cpp
    print_result(row);
    append_csv(args.csv, row);
    return err < TOLERANCE ? 0 : 1;
}
```

Print the result line, append it to the CSV (only if `--csv` was given), and return 0 for PASS or 1 for
FAIL, so a failing check stops `make test` and is visible in the job log.

## Questions the professor might ask

1. **Why parallelize over query rows and not over keys?**
   Each row writes only its own output, so threads never write to the same place and no locks or atomic
   operations are needed. Parallelizing over keys would need a reduction for every output element.
2. **Why is the speedup below ideal at 16 threads?**
   Every thread reads all of K and V (L x d floats each) for every row, so the threads compete for memory
   bandwidth and shared cache, and the cores may also run at a lower clock when all are busy.
3. **What does `schedule(static)` do, and would `dynamic` be better?**
   Static splits the rows into equal blocks once. Every row costs the same, so static has no imbalance
   and no scheduling overhead. With `--causal` rows have different costs (row i has i + 1 keys), so
   dynamic would balance better, but causal mode is only used for the tiny GPT-2 example.
4. **Why is `scratch` allocated outside the parallel loop?**
   Allocating memory inside the loop for every row would be slow and would make threads wait on the
   memory allocator. One allocation, split into per-thread slices, avoids that.
5. **Why use `omp_get_wtime` and not `clock()`?**
   `clock()` measures CPU time summed over all threads, which grows with the thread count. `omp_get_wtime`
   measures wall clock time, which is what the user waits for.
