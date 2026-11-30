# Line by line explanation of the code base

This folder explains every file of the project in plain English. Each explanation file contains the
**complete** code of one source file, split into small numbered chunks, with an explanation after each
chunk, and ends with "Questions the professor might ask". Every line of the code base appears in exactly
one chunk.

The folders mirror the repository: the explanation of `gpu/kernels.cu` is `explained/gpu/kernels.cu.md`.

## Reading order

Read in this order; each file builds on the ones before it.

| # | File | What you learn |
| --- | --- | --- |
| 1 | [common/data.h](common/data.h.md) | how the inputs Q, K, V are generated identically everywhere |
| 2 | [common/demo.h](common/demo.h.md) | the 4-word example (cat, sat, mat, it) |
| 3 | [common/check.h](common/check.h.md) | the reference attention and the PASS/FAIL check |
| 4 | [common/timer.h](common/timer.h.md) | median timing and GFLOP/s |
| 5 | [common/csv.h](common/csv.h.md) | the result line and the CSV file |
| 6 | [common/args.h](common/args.h.md) | the command line options |
| 7 | [cpu/attention_omp.cpp](cpu/attention_omp.cpp.md) | **version 1, cpu_omp**: attention with OpenMP |
| 8 | [gpu/kernels.h](gpu/kernels.h.md) | the GPU interface and the `CUDA_CHECK` macro |
| 9 | [gpu/kernels.cu](gpu/kernels.cu.md) | **versions 2 and 3**: the naive and tiled CUDA kernels |
| 10 | [gpu/main_gpu.cu](gpu/main_gpu.cu.md) | the single GPU program: copies, warm-up, CUDA event timing |
| 11 | [mpi/main_mpi.cpp](mpi/main_mpi.cpp.md) | **version 4, mpi_gpu**: one GPU per rank, MPI_Allgather |
| 12 | [common/io.h](common/io.h.md) | the binary files used for GPT-2 |
| 13 | [Makefile](Makefile.md) | how everything is compiled |
| 14 | [jobs/job_cpu.slurm](jobs/job_cpu.slurm.md) | the CPU batch job on CARC Discovery |
| 15 | [jobs/job_gpu.slurm](jobs/job_gpu.slurm.md) | the GPU batch job (and the GPT-2 kernel runs) |
| 16 | [jobs/job_mpi.slurm](jobs/job_mpi.slurm.md) | the multi-GPU batch job (2 nodes x 2 GPUs) |
| 17 | [analysis/plot.py](analysis/plot.py.md) | the scaling charts and the performance model |
| 18 | [analysis/gpt2_heatmap.py](analysis/gpt2_heatmap.py.md) | GPT-2 attention heatmaps from our kernel |

## How the files connect

```
                       common/data.h  (same Q, K, V on every machine, rank and GPU)
                              |
          +-------------------+--------------------+----------------------+
          |                   |                    |                      |
          v                   v                    v                      v
   cpu/attention_omp.cpp   gpu/main_gpu.cu      gpu/main_gpu.cu        mpi/main_mpi.cpp
   cpu_omp                 gpu_naive            gpu_tiled              mpi_gpu
   (OpenMP rows)           (kernels.cu:         (kernels.cu:           (tiled kernels on L/P rows
                            naive kernels)       tiled kernels)         + MPI_Allgather of K, V)
          |                   |                    |                      |
          +---------+---------+--------------------+----------------------+
                    |   every version: common/check.h (PASS/FAIL), common/timer.h, common/csv.h
                    v
           results/results.csv   (one line per run, written by jobs/*.slurm)
                    |
                    v
           analysis/plot.py  -->  omp_scaling.png, cpu_vs_gpu.png, mpi_scaling.png, mpi_model.png

   GPT-2 path:
   analysis/gpt2_heatmap.py extract  -->  results/gpt2/*.qkv.bin  (real Q, K, V of GPT-2)
          -->  gpu_attention --load --causal --dump-probs  (our naive kernel, common/io.h)
          -->  results/gpt2/*.kernel.bin  -->  analysis/gpt2_heatmap.py plot  -->  gpt2_attention.png
```

In words: one input generator feeds four versions (cpu_omp, gpu_naive, gpu_tiled, mpi_gpu), which all check
themselves against the same reference and write one CSV line per run. The plots read the CSV. Separately,
GPT-2's real Q and K go through the naive kernel to make the heatmaps.

## Dry run: the 4-word example traced through the code

`./bin/cpu_omp --demo` runs this example. We follow the row for **"it"** through the actual code. The GPU
version (`./bin/gpu_attention --demo`) computes the same numbers with the kernels; that path is traced at
the end.

### Step 0: the inputs (`common/demo.h`, lines 6 to 9)

Four words, two numbers each, used as Q, K and V at the same time (Q = K = V = X):

| word | vector |
| --- | --- |
| cat | [1.0, 0.0] |
| sat | [0.0, 1.0] |
| mat | [0.5, 0.5] |
| it | [0.9, 0.1] |

`run_demo` (`cpu/attention_omp.cpp`, lines 55 to 59) calls
`attention_omp(DEMO_X, DEMO_X, DEMO_X, O, P, 4, 2, 1.0f, false)`: L = 4, d = 2, scale = 1.0 (the demo skips
the 1 / sqrt(d) scaling).

### Step 1: which thread handles "it" (`cpu/attention_omp.cpp`, lines 20 to 24)

`#pragma omp parallel for` splits rows 0 to 3 over the threads. "it" is row **i = 3**. Its thread points `s`
at its own scratch slice, `q` at X[3] = [0.9, 0.1], and since the demo is not causal, `num_keys = 4`.

### Step 2: the scores (lines 26 to 33)

For each key j, `dot = q[0] * kj[0] + q[1] * kj[1]`, times `scale = 1`:

| j | key | dot product | `s[j]` | `row_max` after this key |
| --- | --- | --- | --- | --- |
| 0 | cat [1.0, 0.0] | 0.9 x 1.0 + 0.1 x 0.0 | 0.90 | 0.90 |
| 1 | sat [0.0, 1.0] | 0.9 x 0.0 + 0.1 x 1.0 | 0.10 | 0.90 |
| 2 | mat [0.5, 0.5] | 0.9 x 0.5 + 0.1 x 0.5 | 0.50 | 0.90 |
| 3 | it [0.9, 0.1] | 0.9 x 0.9 + 0.1 x 0.1 | 0.82 | 0.90 |

Note that "it" scores higher with "cat" (0.90) than with itself (0.82): "cat" points in almost the same
direction and is a little longer.

### Step 3: the stable softmax (lines 35 to 40)

Each score becomes `exp(s[j] - row_max)` with `row_max = 0.9`, and the results are added up:

| j | `s[j] - row_max` | `exp(...)` |
| --- | --- | --- |
| cat | 0.00 | 1.0000 |
| sat | -0.80 | 0.4493 |
| mat | -0.40 | 0.6703 |
| it | -0.08 | 0.9231 |
| | **sum** | **3.0428** |

`inv_sum = 1 / 3.0428 = 0.3286`.

### Step 4: probabilities and output (lines 42 to 49)

`o` (output row 3) starts at [0, 0]. For each key, `p = s[j] * inv_sum`, the demo stores p in `P_out`, and
`o += p * V[j]`:

| j | p | p as % | `p * V[j]` | `o` after this key |
| --- | --- | --- | --- | --- |
| cat | 0.3286 | 32.9% | 0.3286 x [1.0, 0.0] = [0.3286, 0.0000] | [0.3286, 0.0000] |
| sat | 0.1477 | 14.8% | 0.1477 x [0.0, 1.0] = [0.0000, 0.1477] | [0.3286, 0.1477] |
| mat | 0.2203 | 22.0% | 0.2203 x [0.5, 0.5] = [0.1102, 0.1102] | [0.4388, 0.2578] |
| it | 0.3034 | 30.3% | 0.3034 x [0.9, 0.1] = [0.2730, 0.0303] | [0.7118, 0.2882] |

So "it" spends about a third of its attention on "cat", and its new vector **[0.71, 0.29]** has moved toward
"cat" [1, 0]. In a real model, this is how "it" collects information about the cat.

### Step 5: printing and checking (`common/demo.h`, lines 12 to 46)

`report_demo` prints three tables. The program prints exactly this:

```
Scores S = X X^T (no scaling)
           cat     sat     mat      it
   cat    1.00    0.00    0.50    0.90
   sat    0.00    1.00    0.50    0.10
   mat    0.50    0.50    0.50    0.50
    it    0.90    0.10    0.50    0.82

Attention P = softmax(S), in percent
           cat     sat     mat      it
   cat   34.7%   12.8%   21.1%   31.4%
   sat   15.5%   42.0%   25.5%   17.1%
   mat   25.0%   25.0%   25.0%   25.0%
    it   32.9%   14.8%   22.0%   30.3%

Output O = P X
   cat  [0.735, 0.265]
   sat  [0.436, 0.564]
   mat  [0.600, 0.400]
    it  [0.712, 0.288]

Demo check (row "it"): PASS
```

Lines 39 to 43 of `demo.h` compare row "it" with the hand computed values {0.3286, 0.1477, 0.2203, 0.3034}
and {0.7118, 0.2882} within 0.001, and line 44 prints PASS. `run_demo` returns 0, so `make test` continues.

"mat" attends 25% to every word because its dot product is 0.5 with all of them (including itself), so all
four exponentials are equal.

### The same example on the GPU (`gpu_attention --demo`)

`run_demo` in `gpu/main_gpu.cu` (lines 21 to 39) copies X to the GPU and calls `attention_naive` with
`num_q = L = 4`, `d = 2`:

1. **`scores_naive`**: grid of 1 x 1 blocks of 16 x 16 threads (`blocks_for(4) = 1`). Only the 16 threads with
   i < 4 and j < 4 do work; thread (x = 0, y = 3) computes S[3][0] = 0.9 x 1.0 + 0.1 x 0.0 = 0.90, the score of
   "it" with "cat". The other 240 threads return at once.
2. **`softmax_rows`**: 4 blocks of 256 threads, block 3 handles row "it". Threads 0 to 3 hold one entry each,
   threads 4 to 255 hold nothing (their local max is minus infinity and their local sum 0). The max
   reduction gives 0.90, the sum reduction gives 3.0428, and each of threads 0 to 3 writes its probability
   back into S, which becomes 0.3286, 0.1477, 0.2203, 0.3034.
3. **`output_naive`**: grid of 1 x 1 blocks (`blocks_for(2) = 1`, `blocks_for(4) = 1`). Thread (x = 0, y = 3)
   computes O[3][0] = 0.3286 x 1.0 + 0.1477 x 0.0 + 0.2203 x 0.5 + 0.3034 x 0.9 = 0.7118, and thread
   (x = 1, y = 3) computes O[3][1] = 0.2882.

The results are copied back and `report_demo` prints the same tables and the same PASS.

## Other files in the repository

`.gitignore` (tells git not to track `bin/`, `build/` and Python caches), `.gitattributes` (keeps Unix line
endings so the Slurm scripts run on Linux, and marks `.png` and `.bin` files as binary), `README.md` (the
project overview), and `results/` (generated data, including the GPT-2 input files in `results/gpt2/`) are
not code and have no explanation file.
