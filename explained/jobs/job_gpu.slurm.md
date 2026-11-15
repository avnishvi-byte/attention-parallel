# jobs/job_gpu.slurm

**What this file is for:** the Slurm batch job for the single GPU versions. It builds `bin/gpu_attention`
for the GPU it lands on, runs the 4-word demo, times gpu_naive and gpu_tiled for L = 1024, 2048, 4096 and
8192 (d = 64), and, if the GPT-2 input files are present, runs our kernel on every GPT-2 head for the heatmaps.

**Submit from the project folder:** `sbatch jobs/job_gpu.slurm`. Lines starting with `#SBATCH` are read by
Slurm before the script runs.

## The code, chunk by chunk

### Chunk 1 (line 1)

```bash
#!/bin/bash
```

Run the script with bash.

### Chunk 2 (line 2)

```bash
#SBATCH --job-name=attn_gpu
```

`--job-name=attn_gpu`: the name shown in `squeue`.

### Chunk 3 (line 3)

```bash
#SBATCH --account=anakano_429
```

`--account=anakano_429`: the course allocation that is charged for the GPU time.

### Chunk 4 (line 4)

```bash
#SBATCH --partition=gpu
```

`--partition=gpu`: the Discovery partition that contains the GPU nodes.

### Chunk 5 (line 5)

```bash
#SBATCH --gres=gpu:a100:1
```

`--gres=gpu:a100:1`: "generic resource": ask for 1 GPU of type A100. To accept any GPU type, use `gpu:1`;
to ask for another type, use for example `gpu:v100:1` or `gpu:a40:1`.

### Chunk 6 (lines 6 to 7)

```bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
```

One node and one task (one process), since this program uses one GPU.

### Chunk 7 (line 8)

```bash
#SBATCH --cpus-per-task=4
```

`--cpus-per-task=4`: 4 CPU cores. The GPU does the heavy work; the CPU prepares inputs and runs the
correctness check, for which one core would do, but a few cores make compiling faster.

### Chunk 8 (line 9)

```bash
#SBATCH --mem=16G
```

`--mem=16G`: 16 GB of host memory, enough for the inputs and the L x L probability copy when needed.

### Chunk 9 (line 10)

```bash
#SBATCH --time=00:14:00
```

`--time=00:14:00`: a 14-minute limit, so the job schedules quickly. All runs together take a few minutes.

### Chunk 10 (lines 11 to 12)

```bash
#SBATCH --output=results/job_gpu_%j.out

```

`--output=results/job_gpu_%j.out`: the log file, with `%j` replaced by the job number. Line 12 is blank.

### Chunk 11 (lines 13 to 17)

```bash
# Slurm reads the #SBATCH lines above before any variable exists, so if you change the
# account, partition or GPU type, edit them there too (or pass them to sbatch, which wins).
ACCOUNT=anakano_429
PARTITION=gpu
GPU_TYPE=a100
```

Readable copies of the Slurm settings, used for printing. `#SBATCH` lines cannot use variables, so if the
account, partition or GPU type changes, both places must be edited (or the values passed to `sbatch` on the
command line, which overrides the file).

### Chunk 12 (lines 18 to 19)

```bash
# Placeholder module names: confirm them on Discovery with `module avail` / `module spider cuda`.
MODULES="gcc cuda"
```

`MODULES="gcc cuda"`: the compiler and the CUDA toolkit (which provides `nvcc`). These are placeholders:
confirm the names with `module avail` or `module spider cuda` on Discovery.

### Chunk 13 (lines 20 to 23)

```bash
CSV=results/results.csv
D=64
REPS=10

```

The results file, head dimension and number of timed repetitions. Line 23 is blank.

### Chunk 14 (lines 24 to 28)

```bash
cd "$SLURM_SUBMIT_DIR"
mkdir -p results
module purge
module load $MODULES

```

Go to the folder where `sbatch` was run, make sure `results/` exists, start from a clean module environment
and load the modules. Line 28 is blank.

### Chunk 15 (lines 29 to 33)

```bash
echo "account=$ACCOUNT partition=$PARTITION gpu=$GPU_TYPE"
hostname
nvidia-smi
lscpu

```

Record the run conditions in the log: account, partition and GPU type, the node name, the GPU state and
model (`nvidia-smi`), and the CPU (`lscpu`). Line 33 is blank.

### Chunk 16 (lines 34 to 35)

```bash
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
ARCH="sm_${CAP:-80}"
```

Detect the GPU architecture on the node: `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` prints
for example "8.0", `head -n 1` keeps the first GPU, `tr -d '.'` removes the dot to give "80". `ARCH` becomes
`sm_80`. `${CAP:-80}` uses 80 if the query printed nothing (for example with an old driver).

### Chunk 17 (lines 36 to 38)

```bash
echo "Building for $ARCH"
make -B gpu ARCH="$ARCH" || exit 1

```

Build for that architecture. `make -B` forces a rebuild so an old binary for another GPU type is never
reused, and `|| exit 1` stops the job if compilation fails. Line 38 is blank.

### Chunk 18 (lines 39 to 40)

```bash
./bin/gpu_attention --demo

```

Run the 4-word demo on the GPU first. If the kernels are wrong, this shows it immediately in the log.
Line 40 is blank.

### Chunk 19 (lines 41 to 46)

```bash
for L in 1024 2048 4096 8192; do
    for KERNEL in naive tiled; do
        ./bin/gpu_attention --kernel "$KERNEL" --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
    done
done

```

The benchmark: for every L and both versions, run `gpu_attention` and append the result to the CSV. These
16 lines become `cpu_vs_gpu.png`. Line 46 is blank.

### Chunk 20 (lines 47 to 48)

```bash
# GPT-2 heads saved by `python analysis/gpt2_heatmap.py extract` (skipped if not copied over yet).
if ls results/gpt2/*.qkv.bin >/dev/null 2>&1; then
```

The GPT-2 step. `ls results/gpt2/*.qkv.bin` succeeds only if at least one GPT-2 input file exists (its
output is thrown away with `>/dev/null 2>&1`); otherwise the whole block is skipped.

### Chunk 21 (lines 49 to 52)

```bash
    for QKV in results/gpt2/*.qkv.bin; do
        ./bin/gpu_attention --load "$QKV" --causal --reps 1 --dump-probs "${QKV%.qkv.bin}.kernel.bin"
    done
fi
```

For every saved head, run the naive kernel on the GPT-2 Q, K, V with the causal mask, once (`--reps 1`), and
save the probabilities next to the input. `${QKV%.qkv.bin}` removes the `.qkv.bin` ending, so
`L04H03.qkv.bin` produces `L04H03.kernel.bin`. No `--csv` is given, so these runs do not appear in the
benchmark results.

## Questions the professor might ask

1. **Why detect the architecture inside the job?**
   Discovery has several GPU types. If the job lands on a GPU different from the one assumed, code built for
   the wrong architecture would fail to run. Reading `compute_cap` on the node always gives the right one.
2. **Why run the demo before the benchmark?**
   It is a fast, hand checkable unit test. If it fails, the benchmark numbers are meaningless, and the log
   shows the problem at the top.
3. **Why is the GPT-2 step in the GPU job?**
   It needs a GPU but only takes seconds, so adding it to this job avoids a separate submission. It is
   skipped automatically if the files are missing.
4. **What does `--gres=gpu:a100:1` guarantee?**
   That the job gets one A100 to itself. Other jobs may share the node but not that GPU.
