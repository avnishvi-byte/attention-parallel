# gpu/main_gpu.cu

**What this file is for:** the program `bin/gpu_attention`, which runs versions 2 and 3 (**gpu_naive** and
**gpu_tiled**) on one GPU. It prepares the inputs on the CPU, copies them to the GPU, times the kernels from
`kernels.cu`, copies the result back, checks it and writes the CSV line. It also handles the 4-word demo
and the GPT-2 options `--load`, `--dump-probs` and `--causal`.

**Build:** `make gpu` (compiled by `nvcc`).
**Run:** `./bin/gpu_attention --kernel tiled --L 4096 --reps 10 --csv results/results.csv`

**The life of a GPU run:** create inputs on the CPU (host) -> allocate GPU (device) memory -> copy Q, K, V
to the device (timed as `h2d_ms`) -> 2 warm-up runs -> `--reps` timed runs -> copy O back -> check on the CPU.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 5)

```cuda
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

```

Standard headers: `<cmath>` for `std::sqrt`, `<cstdio>` for `printf`, `<string>` and `<vector>`.

### Chunk 2 (lines 6 to 14)

```cuda
#include "args.h"
#include "check.h"
#include "csv.h"
#include "data.h"
#include "demo.h"
#include "io.h"
#include "kernels.h"
#include "timer.h"

```

The project headers. `io.h` reads and writes the GPT-2 files, `kernels.h` declares the two GPU functions
and the `CUDA_CHECK` macro, the rest are the shared `common/` helpers.

### Chunk 3 (lines 15 to 20)

```cuda
static float elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

```

`elapsed_ms` asks CUDA how many milliseconds passed between two recorded events. A CUDA event is a
time stamp recorded **on the GPU**, in the GPU's own stream of work, so it measures exactly the GPU time
between the two points. Line 20 is blank.

### Chunk 4 (lines 21 to 24)

```cuda
static int run_demo(bool causal) {
    const size_t x_bytes = DEMO_L * DEMO_D * sizeof(float);
    const size_t s_bytes = DEMO_L * DEMO_L * sizeof(float);
    float *dX, *dS, *dO;
```

`run_demo` runs the 4-word example on the GPU. `x_bytes` is the size of X (4 x 2 floats = 32 bytes) and
`s_bytes` the size of the 4 x 4 score matrix. The `d` prefix in `dX`, `dS`, `dO` is a common convention
for pointers to **device** (GPU) memory.

### Chunk 5 (lines 25 to 29)

```cuda
    CUDA_CHECK(cudaMalloc(&dX, x_bytes));
    CUDA_CHECK(cudaMalloc(&dS, s_bytes));
    CUDA_CHECK(cudaMalloc(&dO, x_bytes));
    CUDA_CHECK(cudaMemcpy(dX, DEMO_X, x_bytes, cudaMemcpyHostToDevice));

```

`cudaMalloc` allocates GPU memory and writes its address into the pointer. `cudaMemcpy` with
`cudaMemcpyHostToDevice` copies the demo vectors from CPU memory to GPU memory.

### Chunk 6 (lines 30 to 31)

```cuda
    attention_naive(dX, dX, dX, dS, dO, DEMO_L, DEMO_L, DEMO_D, 1.0f, causal);

```

Run the naive attention with Q = K = V = X (the same device pointer three times), 4 queries, 4 keys,
d = 2, scale 1.0 (no 1 / sqrt(d) in the demo).

### Chunk 7 (lines 32 to 34)

```cuda
    std::vector<float> P(DEMO_L * DEMO_L), O(DEMO_L * DEMO_D);
    CUDA_CHECK(cudaMemcpy(P.data(), dS, s_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(O.data(), dO, x_bytes, cudaMemcpyDeviceToHost));
```

Copy the results back: `dS` now holds the probabilities (the softmax ran in place), and `dO` holds the
output. `cudaMemcpy` back to the host also waits for the kernels to finish, so the data is complete.

### Chunk 8 (lines 35 to 40)

```cuda
    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dO));
    return report_demo(P.data(), O.data()) ? 0 : 1;
}

```

Free the GPU memory, then print and check the result with the same `report_demo` the CPU uses. Return 0
on PASS, 1 on FAIL.

### Chunk 9 (lines 41 to 43)

```cuda
int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    const bool tiled = args.kernel == "tiled";
```

`main` reads the options. `tiled` is true for `--kernel tiled`.

### Chunk 10 (lines 44 to 49)

```cuda
    if (tiled && (args.demo || args.causal || !args.load.empty() || !args.dump_probs.empty())) {
        fprintf(stderr, "--demo, --causal, --load and --dump-probs need --kernel naive\n");
        return 1;
    }
    if (args.demo) return run_demo(args.causal);

```

The demo, the causal mask and the GPT-2 file options are defined for the naive version only, so asking for
them together with `--kernel tiled` is an error. With `--demo`, run the example and stop.

### Chunk 11 (lines 50 to 51)

```cuda
    int L = args.L, d = args.d;
    std::vector<float> Q, K, V;
```

`L` and `d` start from the command line, but are not `const` because `--load` may replace them with the
size stored in the GPT-2 file. Q, K, V start empty.

### Chunk 12 (lines 52 to 57)

```cuda
    if (!args.load.empty()) {
        if (!load_qkv(args.load, L, d, Q, K, V)) {
            fprintf(stderr, "could not read Q, K, V from %s\n", args.load.c_str());
            return 1;
        }
        printf("Loaded %s: L=%d d=%d\n", args.load.c_str(), L, d);
```

GPT-2 mode: read Q, K and V (and L, d) from the file. If that fails, explain why and stop.

### Chunk 13 (lines 58 to 66)

```cuda
    } else {
        const size_t n = static_cast<size_t>(L) * d;
        Q.resize(n);
        K.resize(n);
        V.resize(n);
        fill_rows(Q.data(), MAT_Q, 0, L, d, args.seed);
        fill_rows(K.data(), MAT_K, 0, L, d, args.seed);
        fill_rows(V.data(), MAT_V, 0, L, d, args.seed);
    }
```

Benchmark mode: size the three matrices and fill them with the deterministic generator, exactly as the
CPU version does, so all versions compute on the same numbers.

### Chunk 14 (lines 67 to 72)

```cuda
    const size_t n = static_cast<size_t>(L) * d;
    const size_t qkv_bytes = n * sizeof(float);
    const size_t s_bytes = static_cast<size_t>(L) * L * sizeof(float);
    std::vector<float> O(n);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

```

Sizes in bytes: each of Q, K, V, O is `L * d * 4` bytes, and S is `L * L * 4` bytes (64 MB for L = 4096).
`O` is the host buffer that will receive the result. `scale = 1 / sqrt(d)`.

### Chunk 15 (lines 73 to 76)

```cuda
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s\n", prop.name);

```

Ask CUDA for the properties of GPU number 0 and print its name (for example "NVIDIA A100-SXM4-80GB"), so
every log shows which GPU produced the numbers.

### Chunk 16 (lines 77 to 83)

```cuda
    float *dQ, *dK, *dV, *dS, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dK, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dV, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dO, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dS, s_bytes));

```

Allocate the five device arrays. All of them stay on the GPU during the timed runs, so the timing measures
only the kernels and not memory allocation.

### Chunk 17 (lines 84 to 87)

```cuda
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

```

Create the two events used as start and stop time stamps.

### Chunk 18 (lines 88 to 91)

```cuda
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(dQ, Q.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, K.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, V.data(), qkv_bytes, cudaMemcpyHostToDevice));
```

The PCIe measurement: record `start`, copy Q, K and V from host to device, record `stop`.

### Chunk 19 (lines 92 to 95)

```cuda
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    const double h2d_ms = elapsed_ms(start, stop);

```

`cudaEventSynchronize(stop)` makes the CPU wait until the GPU has reached the `stop` event, so the
measurement is complete. The elapsed time is the host to device copy time, `h2d_ms`. It is reported
separately, not added to the kernel time.

### Chunk 20 (lines 96 to 101)

```cuda
    auto attention = [&]() {
        if (tiled)
            attention_tiled(dQ, dK, dV, dS, dO, L, L, d, scale);
        else
            attention_naive(dQ, dK, dV, dS, dO, L, L, d, scale, args.causal);
    };
```

A lambda named `attention` runs one complete attention (3 kernel launches) with the chosen version. It is
used for both the warm-up and the timed runs, so they cannot differ by accident. Q has all L rows here,
so `num_q = L`.

### Chunk 21 (lines 102 to 104)

```cuda
    for (int w = 0; w < 2; ++w) attention();
    CUDA_CHECK(cudaDeviceSynchronize());

```

Two warm-up runs. The first launch of a kernel includes one-time costs (loading the code onto the GPU,
waking the GPU from a power saving state), which should not be counted. `cudaDeviceSynchronize` waits until
they are done.

### Chunk 22 (lines 105 to 108)

```cuda
    std::vector<double> times;
    for (int r = 0; r < args.reps; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        attention();
```

The timed runs: record `start`, launch the three kernels (asynchronously)...

### Chunk 23 (lines 109 to 114)

```cuda
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        times.push_back(elapsed_ms(start, stop));
    }
    const double ms = median(times);

```

...record `stop` right behind them in the same stream, wait for it, and store the elapsed GPU time. The
events measure from the moment the GPU reaches `start` until it reaches `stop`, which is exactly the
kernel time. After all reps, the median is the reported time.

### Chunk 24 (lines 115 to 118)

```cuda
    CUDA_CHECK(cudaMemcpy(O.data(), dO, qkv_bytes, cudaMemcpyDeviceToHost));
    if (!args.dump_probs.empty()) {
        std::vector<float> P(static_cast<size_t>(L) * L);
        CUDA_CHECK(cudaMemcpy(P.data(), dS, s_bytes, cudaMemcpyDeviceToHost));
```

Copy the output O back to the CPU. With `--dump-probs`, also copy the L x L probability matrix, which
the softmax kernel left in `dS`.

### Chunk 25 (lines 119 to 125)

```cuda
        if (!save_matrix(args.dump_probs, P.data(), L, L)) {
            fprintf(stderr, "could not write %s\n", args.dump_probs.c_str());
            return 1;
        }
        printf("Wrote attention probabilities to %s\n", args.dump_probs.c_str());
    }

```

Write the probabilities to the file with `save_matrix` (from `io.h`), or stop with an error if that fails.
`gpt2_heatmap.py plot` reads this file.

### Chunk 26 (lines 126 to 129)

```cuda
    const std::vector<int> rows = pick_check_rows(L, args.check_rows, args.seed);
    const float err =
        check_output(Q.data(), K.data(), V.data(), O.data(), L, d, scale, rows, args.causal);

```

Correctness check on the CPU: choose the rows, compare with the double precision reference (with the
causal mask if `--causal` was given), and get the largest error.

### Chunk 27 (lines 130 to 134)

```cuda
    ResultRow row;
    row.version = tiled ? "gpu_tiled" : "gpu_naive";
    row.L = L;
    row.d = d;
    row.workers = 1;
```

Fill the result row: the version name depends on `--kernel`, and `workers` is 1 (one GPU).

### Chunk 28 (lines 135 to 143)

```cuda
    row.time_ms = ms;
    row.compute_ms = ms;
    row.h2d_ms = h2d_ms;
    row.gflops = attention_gflops(L, d, ms);
    row.max_abs_err = err;
    row.status = status_of(err);
    print_result(row);
    append_csv(args.csv, row);

```

`time_ms` and `compute_ms` are the median kernel time, `h2d_ms` the copy time, then GFLOP/s, the error and
PASS/FAIL. Print the line and append it to the CSV.

### Chunk 29 (lines 144 to 152)

```cuda
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dO));
    CUDA_CHECK(cudaFree(dS));
    return err < TOLERANCE ? 0 : 1;
}
```

Clean up: destroy the events and free all GPU memory. Return 0 for PASS or 1 for FAIL.

## Questions the professor might ask

1. **Why time with CUDA events and not with a CPU timer?**
   Kernel launches are asynchronous: the CPU call returns immediately while the GPU is still working. A
   CPU timer would measure only the launch. Events are recorded on the GPU itself, in order with the
   kernels, so they measure the real GPU time.
2. **Why are there warm-up runs?**
   The first launches pay one-time costs (code loading, clock ramp-up, caches). Two warm-ups remove those
   from the measurement, so the median shows the steady state speed.
3. **Is the host to device copy included in time_ms?**
   No. It is reported separately as `h2d_ms`, because in a real model the data would already be on the
   GPU. It shows the PCIe cost: about 3 MB for L = 4096, which takes a fraction of a millisecond.
4. **Why does `--dump-probs` read `dS`?**
   The softmax kernel works in place: after it runs, the score matrix S holds the probabilities P. Copying
   S back gives exactly the attention matrix that the output kernel used.
5. **What happens if a CUDA call fails?**
   `CUDA_CHECK` prints the error message with the file and line and exits with code 1, so the job log
   shows exactly what went wrong.
