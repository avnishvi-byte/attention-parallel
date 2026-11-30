# Parallel Attention on GPUs

CSCI 596 (Scientific Computing and Visualization) final project, USC.

## The project in four animations

**1. The problem.** Each word gets three lists of d = 64 numbers: q (what it looks for), k (what it
offers) and v (what it hands over). Every word's q is compared with every word's k, so L words make an
L x L grid of squares.

![Every word looks at every word](docs/1_attention_grid.svg)

**2. Version 1, cpu_omp.** OpenMP hands the rows out to CPU threads, which fill them at the same time.

![OpenMP threads share out the rows](docs/2_openmp_rows.svg)

**3. Versions 2 and 3, gpu_naive and gpu_tiled.** The tiled kernel fetches each word once per tile into
fast shared memory, instead of once per square.

![Naive vs tiled CUDA](docs/3_naive_vs_tiled.svg)

**4. Version 4, mpi_gpu.** The rows are split over several GPUs; MPI shares the K and V words first.

![MPI splits the rows over 4 GPUs](docs/4_mpi_split.svg)

The animations use 8 words so every square is visible. They are made by `analysis/make_animations.py`.

This project implements transformer self-attention (single head, FP32) four ways: OpenMP on the CPU,
a naive CUDA version, a shared memory tiled CUDA version, and MPI + CUDA across several GPUs. Every
version is checked against the same CPU reference and timed the same way. A simple performance model
predicts multi-GPU scaling and is compared with the measured numbers. Finally, the naive kernel is fed
the real queries and keys of GPT-2 to visualize what a trained language model pays attention to.

## The molecular dynamics analogy

Attention is an all-pairs problem, just like molecular dynamics (MD).

| Molecular dynamics | Attention |
| --- | --- |
| N atoms | L tokens (words) |
| every atom interacts with every atom | every word attends to every word |
| pair force from distance | pair score from a dot product q_i . k_j |
| sum the forces on each atom | weighted sum of values for each word |
| O(N^2) work per step | O(L^2 d) work per layer |
| spatial decomposition over ranks | query rows split over GPUs |
| atoms near a boundary are copied between ranks | keys and values are gathered to every rank |

The same tools that make MD fast (data reuse in fast memory, splitting the work over processors,
and paying for communication) make attention fast.

## The math

For L tokens and head dimension d, with Q, K, V stored as row-major L x d arrays:

```
S = Q K^T / sqrt(d)        L x L scores
P = softmax(S) per row     the row max is subtracted before exp, for numerical stability
O = P V                    L x d output
```

FLOP count reported everywhere: **4 L^2 d** (2 L^2 d for Q K^T and 2 L^2 d for P V).
The softmax FLOPs (about 5 L^2) are ignored, so the GFLOP/s numbers are slight underestimates.

## Repository layout

```
common/     data.h (deterministic input generator), check.h (CPU reference and comparison),
            timer.h (median, GFLOP/s), csv.h (result line), args.h (command line), demo.h (4-word example)
            io.h (binary files for the GPT-2 step)
cpu/        attention_omp.cpp        cpu_omp: OpenMP, one query row per loop iteration
gpu/        kernels.h, kernels.cu    naive and tiled CUDA kernels
            main_gpu.cu              gpu_naive and gpu_tiled driver (bin/gpu_attention --kernel ...)
mpi/        main_mpi.cpp             mpi_gpu: MPI + CUDA, one GPU per rank
jobs/       job_cpu.slurm, job_gpu.slurm, job_mpi.slurm
analysis/   plot.py (charts), gpt2_heatmap.py (GPT-2 attention heatmaps),
            make_animations.py (the animated pictures at the top of this README)
docs/       the four animated SVG pictures (generated)
results/    results.csv, job logs and PNGs (generated)
explained/  line by line explanation of the whole code base
```

## The four versions

1. **cpu_omp** (`bin/cpu_omp`): `#pragma omp parallel for` over query rows. Each thread computes one
   full row of scores, its softmax, and its output row. This is the reference.
2. **gpu_naive** (`bin/gpu_attention --kernel naive`): three kernels. The scores kernel uses one thread per
   (i, j) pair, the softmax kernel uses one block per row with shared memory reductions for the max and
   the sum, and the output kernel uses one thread per output element (i, k). Everything reads global memory.
3. **gpu_tiled** (`bin/gpu_attention --kernel tiled`): the scores and output kernels load 16 x 16 tiles
   (`TILE = 16`) into shared memory so each value read from global memory is reused 16 times.
   The softmax kernel is shared with gpu_naive.
4. **mpi_gpu** (`bin/mpi_gpu`): one MPI rank per GPU. Rank r owns query rows [r L/P, (r+1) L/P).
   Each rank generates only its own rows of Q, K and V, then `MPI_Allgather` gives every rank all of
   K and V, and each rank runs the tiled kernels on its own rows. `comm_ms` (Allgather) and `compute_ms`
   (kernels) are recorded separately. L must be divisible by P and by 16.

All inputs come from `common/data.h`: value(matrix, row, col, seed) is a splitmix64 hash mapped to
[-1, 1), so every version and every MPI rank produces identical numbers without communicating.

## Correctness checks

Every run compares its output with a double precision CPU reference. For L <= 2048 every row is
checked; for larger L, `--check-rows N` random rows are checked (default 64). In mpi_gpu each rank
checks its own rows and the worst error is combined with `MPI_Allreduce`. A run prints **PASS**
when the max absolute error is below 1e-4.

`--demo` (cpu_omp and gpu_naive) runs a 4-word example with Q = K = V = X and no 1/sqrt(d) scaling:
cat = [1, 0], sat = [0, 1], mat = [0.5, 0.5], it = [0.9, 0.1]. It prints the scores, the softmax
percentages and the outputs, and checks that "it" attends about 33% to cat, 15% to sat, 22% to mat,
30% to itself, with output about [0.71, 0.29].

## Timing and output

* GPU: CUDA events, 2 warm-up runs, then `--reps` runs (default 10), median reported.
  The host to device copy of Q, K and V is timed separately as `h2d_ms`.
* CPU: `omp_get_wtime`, median of `--reps` runs.
* MPI: `MPI_Barrier` before every timed section, `MPI_Wtime`, median per rank, max over ranks.
  `time_ms = comm_ms + compute_ms`.

Every run appends one line to the file given by `--csv`:

```
version,L,d,workers,time_ms,comm_ms,compute_ms,h2d_ms,gflops,max_abs_err,status
```

`workers` is the number of OpenMP threads or GPUs. Fields that do not apply are 0.

## Running on CARC Discovery, step by step

**1. Copy the project to Discovery** (from your laptop, in the folder that contains `attention-parallel`):

```bash
scp -r attention-parallel <netid>@discovery.usc.edu:~/
```

**2. Log in and go to the project:**

```bash
ssh <netid>@discovery.usc.edu
cd ~/attention-parallel
```

**3. Find the right module names.** The job scripts use the placeholders `gcc`, `cuda` and `openmpi`.
Check what Discovery calls them and edit the `MODULES=` line at the top of each script if needed:

```bash
module avail
module spider cuda
module spider openmpi
```

**4. Quick test on the login node** (CPU only, a few seconds):

```bash
module load gcc
make test
```

**5. Submit the jobs** (each one is under 15 minutes and appends to `results/results.csv`):

```bash
sbatch jobs/job_cpu.slurm
sbatch jobs/job_gpu.slurm
sbatch jobs/job_mpi.slurm
squeue -u $USER
```

Each job writes its log to `results/job_<name>_<jobid>.out`. Look for PASS lines and for the device name.

**6. Make the charts** (on Discovery, or copy `results/results.csv` to your laptop):

```bash
pip install --user numpy pandas matplotlib
python3 analysis/plot.py
```

### Notes about the jobs

* `job_cpu.slurm` runs cpu_omp at L = 2048 with 1, 2, 4, 8 and 16 threads, plus 16 threads at
  L = 1024, 4096 and 8192 so the CPU line on the CPU vs GPU chart is complete.
* `job_gpu.slurm` runs the demo, then gpu_naive and gpu_tiled for L = 1024, 2048, 4096, 8192 (d = 64).
* `job_mpi.slurm` runs mpi_gpu with 1, 2 and 4 GPUs for L = 4096 and 8192. Discovery GPU nodes have at
  most 2 A100, A40 or V100 GPUs, so the job asks for 2 nodes with 2 GPUs each: P = 1 and P = 2 run
  inside one node and P = 4 spans both nodes. It requests V100 nodes, because no two A100 nodes were free
  at the same time.
* The GPU jobs read the compute capability of the GPU they land on and rebuild for it, so the `ARCH`
  default in the Makefile only matters for manual builds. Find it with
  `nvidia-smi --query-gpu=name,compute_cap --format=csv`.
* Slurm reads the `#SBATCH` lines before any shell variable exists, so if you change the account,
  partition or GPU type, edit both the `#SBATCH` line and the variable below it.

## What each chart shows

**`results/omp_scaling.png`**: cpu_omp time (left) and speedup over one thread (right) at L = 2048,
with the ideal linear speedup line. The gap from ideal comes from memory bandwidth and from threads
sharing caches.

**`results/cpu_vs_gpu.png`**: time vs L for cpu_omp with 16 threads, gpu_naive and gpu_tiled on a log
scale (left), and the achieved GFLOP/s (right). Time grows like L^2 for all versions. The gap between
naive and tiled is the benefit of reusing data from shared memory.

**`results/mpi_scaling.png`**: one panel per L. Each bar is one run (1 GPU, 2 GPUs on one node,
4 GPUs on two nodes), split into computation (blue) and communication (orange), labelled with the total
time and the speedup over 1 GPU.

**`results/mpi_model.png`**: for the 4-GPU runs, the time predicted by the model below next to the
measured time, with how far off the model is.

### The performance model

```
T_pred(P) = T_compute(1 GPU) / P + T_comm(P)
T_comm(P) = alpha + bytes(P) / BW,     bytes(P) = 2 L d 4 (P - 1) / P
```

`bytes(P)` is what one rank receives during the Allgather of K and V (2 matrices, 4 bytes per float,
everything except its own slice). `plot.py` fits alpha and BW to the measured `comm_ms` at P = 2
(one point per L, so two points give both unknowns), predicts P = 4, and prints the percent error
between predicted and measured time. The model is calibrated inside one node and then predicts a run
that crosses the network between two nodes, so a large error at P = 4 is expected and is part of the
story: the interconnect, not the GPU, sets the limit. K and V are gathered through host memory, so
`comm_ms` measures MPI over host memory or the network; only `h2d_ms` covers PCIe.

`plot.py` also prints a summary table of the latest run of every configuration.

## Results on CARC Discovery

All 22 benchmark runs passed the correctness check (max error 6e-8 to 1.5e-7, tolerance 1e-4). The raw
numbers are in `results/results.csv` and the job logs in `results/job_*.out`.

| Part | Hardware |
|---|---|
| cpu_omp | AMD EPYC 7513, 16 cores |
| gpu_naive, gpu_tiled, GPT-2 heads | 1 x NVIDIA A100-PCIE-40GB |
| mpi_gpu | 4 x NVIDIA V100-PCIE-32GB, 2 nodes x 2 GPUs |

### OpenMP scaling (L = 2048)

![OpenMP scaling](results/omp_scaling.png)

| Threads | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Time (ms) | 173.4 | 86.4 | 43.7 | 23.7 | 12.2 |
| Speedup | 1.0 | 2.0 | 4.0 | 7.3 | 14.3 |

16 threads reach 14.3x, a parallel efficiency of 89%.

### CPU vs GPU

![CPU vs GPU](results/cpu_vs_gpu.png)

| L | cpu_omp, 16 threads | gpu_naive | gpu_tiled | tiled vs naive | tiled vs CPU |
|---|---|---|---|---|---|
| 1024 | 2.91 ms | 0.445 ms | 0.127 ms | 3.5x | 23x |
| 2048 | 12.17 ms | 1.429 ms | 0.344 ms | 4.2x | 35x |
| 4096 | 46.25 ms | 5.724 ms | 1.446 ms | 4.0x | 32x |
| 8192 | 184.89 ms | 25.416 ms | 4.684 ms | 5.4x | 39x |

Throughput: about 93 GFLOP/s for the CPU, about 750 GFLOP/s for gpu_naive and up to 3.7 TFLOP/s for
gpu_tiled. Both GPU kernels do the same arithmetic; the tiled kernel is faster only because it reuses
data from shared memory instead of reading global memory again.

### Multi-GPU scaling (V100)

![MPI scaling](results/mpi_scaling.png)

| L | GPUs | Total (ms) | Compute (ms) | Comm (ms) | Speedup |
|---|---|---|---|---|---|
| 4096 | 1 | 2.125 | 1.970 | 0.155 | 1.00 |
| 4096 | 2 (1 node) | 1.139 | 0.978 | 0.160 | 1.87 |
| 4096 | 4 (2 nodes) | 1.289 | 0.549 | 0.739 | 1.65 |
| 8192 | 1 | 8.472 | 8.054 | 0.418 | 1.00 |
| 8192 | 2 (1 node) | 4.445 | 4.098 | 0.348 | 1.91 |
| 8192 | 4 (2 nodes) | 3.550 | 2.011 | 1.539 | 2.39 |

How to read the chart: each bar is the time for one attention computation. The blue part (computation)
halves every time the number of GPUs doubles. The orange part (communication: sending K and V between
GPUs with MPI_Allgather) stays small inside one node but grows about 4x once the data crosses the
network between two nodes. At L = 4096 there is so little computation left that four GPUs are slower
than two; at L = 8192 four GPUs still win.

![Performance model vs measurement](results/mpi_model.png)

The performance model, calibrated on the P = 2 runs (alpha = 0, BW = 6.13 GB/s), predicted the P = 4
time 41.9% too low at L = 4096 and 28.8% too low at L = 8192. It was calibrated inside one node, so it
does not know that the network between nodes is slower: a model of multi-node attention has to use
separate intra-node and inter-node bandwidths.

### Cost

The three jobs ran for 11 s, 13 s and 12 s, about 16 service units of the course allocation.

## GPT-2 attention visualization

This follows the suggested final project idea of visualizing how deep neural networks work. We take the
real queries, keys and values of GPT-2 (small, 12 layers, 12 heads, d = 64) for the sentence
"The cat sat on the mat because it was tired", run them through **our own naive CUDA kernel**, and draw
the attention probabilities as heatmaps. GPT-2 is causal (a word can only look at earlier words), so
cpu_omp and gpu_naive have a `--causal` flag that masks every key j > i.

**Step 1: extract (needs internet).** Downloading GPT-2 needs internet. If CARC compute nodes have no
internet, run this on your laptop or in Google Colab:

```bash
pip install torch transformers numpy
python analysis/gpt2_heatmap.py extract
```

This hooks the `c_attn` layer of GPT-2 (which produces Q, K and V for all heads), and for layers 0, 4, 11
and heads 0, 3, 5 (change with `--layers` and `--heads`) writes to `results/gpt2/`:

* `LxxHyy.qkv.bin`: input for the kernel (int32 L, int32 d, then Q, K, V as float32 L x d),
* `LxxHyy.torch.bin`: PyTorch's own attention probabilities for that head (int32 L, int32 L, float32 L x L),
* `meta.json`: the sentence, its tokens, the layers and heads.

**Step 2: run our kernel on Discovery.** Copy the folder over, then submit the GPU job. When
`results/gpt2/*.qkv.bin` exists, `job_gpu.slurm` also runs, for every head:

```bash
scp -r results/gpt2 <netid>@discovery.usc.edu:~/attention-parallel/results/
./bin/gpu_attention --load results/gpt2/L04H03.qkv.bin --causal --dump-probs results/gpt2/L04H03.kernel.bin
```

`--load` reads Q, K and V from the file instead of generating them, and `--dump-probs` writes the L x L
probability matrix that the softmax kernel left in GPU memory. The run is still checked against the CPU
reference (with the causal mask), so it prints PASS or FAIL as usual.

**Step 3: plot** (numpy and matplotlib only, anywhere):

```bash
python3 analysis/gpt2_heatmap.py plot
```

* **`results/gpt2_attention.png`**: a grid of heatmaps (rows: layers, columns: heads). Each row of a
  heatmap is a query word and shows how much it attends to every earlier word. The upper triangle is
  empty because of the causal mask. Each title shows the max difference from PyTorch for that head.
* **`results/gpt2_compare.png`**: one head side by side: our kernel, PyTorch, and the absolute
  difference. The max difference is also printed for every head; on the A100 run it was at most 3.0e-7
  over all 9 heads (FP32 rounding).
  The default head is layer 4, head 3 (change with `plot --compare LAYER HEAD`): in that head "it" puts
  84% of its attention on "cat", so GPT-2 has worked out who was tired.

![GPT-2 layer 4 head 3: our kernel vs PyTorch](results/gpt2_compare.png)

![GPT-2 attention from our CUDA kernel, 9 heads](results/gpt2_attention.png)

What to look for in the grid: layer 0 head 5 is almost a diagonal (each word looks at itself), many
deeper heads put most of their attention on the first token "The" (a known GPT-2 habit, often called an
attention sink), and layer 4 head 3 links "it" to "cat".

## Limitations and future work

* **Fused FlashAttention style kernel.** The three kernels write the full L x L score matrix to global
  memory and read it back twice. A fused kernel would keep a block of scores in shared memory and use an
  online softmax, so memory use drops from O(L^2) to O(L d) and much less memory traffic is needed.
* **FP16 / BF16 and Tensor Cores.** Everything here is FP32. Half precision with Tensor Cores would be
  several times faster on A100 class GPUs.
* **Ring passing with MPI_Sendrecv.** Allgather makes every rank hold all of K and V. Passing K and V
  blocks around a ring with `MPI_Sendrecv`, overlapped with compute, would keep memory per rank at
  O(L d / P) and hide the communication.
* **Multi-node runs.** Only the P = 4 run crosses nodes. More nodes, CUDA-aware MPI (GPU to GPU
  transfers without the host copy) and NCCL would show where the network becomes the bottleneck.
* Single head and a single layer only; no batching, no backward pass.
