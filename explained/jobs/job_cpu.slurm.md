# jobs/job_cpu.slurm

**What this file is for:** a batch job for Slurm, the scheduler on CARC Discovery. Submitting it with
`sbatch jobs/job_cpu.slurm` puts it in a queue; when a node is free, Slurm runs the script on that node.
This job measures the OpenMP version: thread scaling at L = 2048, and a 16-thread baseline at the sizes
used for the GPU comparison. All results are appended to `results/results.csv`.

**How Slurm reads it:** lines starting with `#SBATCH` are instructions to Slurm (for the shell they are
just comments). Slurm reads them only until the first real command, so they must be at the top.

**Submit from the project folder:** `sbatch jobs/job_cpu.slurm`, then watch with `squeue -u $USER`.

## The code, chunk by chunk

### Chunk 1 (line 1)

```bash
#!/bin/bash
```

The "shebang": run this script with bash.

### Chunk 2 (line 2)

```bash
#SBATCH --job-name=attn_cpu
```

`--job-name=attn_cpu`: the name shown by `squeue`, so you can tell your jobs apart.

### Chunk 3 (line 3)

```bash
#SBATCH --account=anakano_429
```

`--account=anakano_429`: the CARC project whose allocation pays for the compute time (the course account).

### Chunk 4 (line 4)

```bash
#SBATCH --partition=main
```

`--partition=main`: the queue to use. On Discovery, `main` is the general CPU partition. No GPU is needed for this job.

### Chunk 5 (line 5)

```bash
#SBATCH --nodes=1
```

`--nodes=1`: everything runs on one machine, as OpenMP threads can only share the memory of one node.

### Chunk 6 (line 6)

```bash
#SBATCH --ntasks=1
```

`--ntasks=1`: one process (OpenMP creates the threads inside it).

### Chunk 7 (line 7)

```bash
#SBATCH --cpus-per-task=16
```

`--cpus-per-task=16`: reserve 16 CPU cores for that process, so the 16-thread run gets 16 real cores
and is not sharing them with other users' jobs.

### Chunk 8 (line 8)

```bash
#SBATCH --mem=8G
```

`--mem=8G`: reserve 8 GB of memory. The largest run (L = 8192, d = 64) needs only a few MB for Q, K, V, O,
so this is plenty.

### Chunk 9 (line 9)

```bash
#SBATCH --time=00:14:00
```

`--time=00:14:00`: the job is stopped after 14 minutes. Short time limits help the job start sooner,
because the scheduler can fit it into gaps. The whole job takes well under that.

### Chunk 10 (lines 10 to 11)

```bash
#SBATCH --output=results/job_cpu_%j.out

```

`--output=results/job_cpu_%j.out`: everything the script prints goes to this file. `%j` becomes the job
number, so every run gets its own log. The `results/` folder must exist when the job starts (it is part of
the repository). Line 11 is blank.

### Chunk 11 (lines 12 to 15)

```bash
# Slurm reads the #SBATCH lines above before any variable exists, so if you change the
# account or partition, edit them there too (or pass them to sbatch, which wins).
ACCOUNT=anakano_429
PARTITION=main
```

The comment explains why the values are repeated below as variables: `#SBATCH` lines cannot use shell
variables, so the variables are a readable copy used for printing. If you change the account or partition,
change both places. `ACCOUNT` and `PARTITION` hold the same values as the `#SBATCH` lines.

### Chunk 12 (lines 16 to 17)

```bash
# Placeholder module name: confirm it on Discovery with `module avail` / `module spider gcc`.
MODULES="gcc"
```

`MODULES` lists the software modules to load. "gcc" is a placeholder: the exact module name (and version)
on Discovery must be confirmed with `module avail` or `module spider gcc`.

### Chunk 13 (lines 18 to 21)

```bash
CSV=results/results.csv
D=64
REPS=10

```

`CSV` is where every run appends its result, `D = 64` is the head dimension, `REPS = 10` timed runs per
measurement. Line 21 is blank.

### Chunk 14 (lines 22 to 23)

```bash
cd "$SLURM_SUBMIT_DIR"
mkdir -p results
```

`cd "$SLURM_SUBMIT_DIR"` moves to the folder where `sbatch` was run (the project folder), so relative paths
like `bin/` and `results/` work. `mkdir -p results` makes sure the results folder exists.

### Chunk 15 (lines 24 to 26)

```bash
module purge
module load $MODULES

```

`module purge` unloads any modules inherited from the login session, so the job always starts from the same
clean state. `module load $MODULES` loads the compiler. Line 26 is blank.

### Chunk 16 (lines 27 to 31)

```bash
echo "account=$ACCOUNT partition=$PARTITION"
hostname
nvidia-smi 2>/dev/null || echo "no GPU on this node"
lscpu

```

Records information about the run in the log: the account and partition, the node name (`hostname`), the
GPU if there is one (on a CPU node `nvidia-smi` fails, its error is hidden by `2>/dev/null` and a message is
printed instead), and the CPU model and core count (`lscpu`). This is needed to explain the numbers later.
Line 31 is blank.

### Chunk 17 (lines 32 to 34)

```bash
make -B cpu || exit 1
./bin/cpu_omp --demo

```

`make -B cpu` rebuilds the CPU program on the compute node (`-B` forces a rebuild), and `|| exit 1` stops
the job if compilation fails. Then the 4-word demo runs as a quick sanity check. Line 34 is blank.

### Chunk 18 (lines 35 to 37)

```bash
export OMP_PROC_BIND=close
export OMP_PLACES=cores

```

`OMP_PROC_BIND=close` and `OMP_PLACES=cores` pin each OpenMP thread to its own core, close to each other.
Without pinning, the operating system may move threads between cores during the run, which adds noise to
the timings. Line 37 is blank.

### Chunk 19 (lines 38 to 42)

```bash
# Thread scaling at L=2048 (omp_scaling.png).
for T in 1 2 4 8 16; do
    OMP_NUM_THREADS=$T ./bin/cpu_omp --L 2048 --d "$D" --reps "$REPS" --csv "$CSV"
done

```

Thread scaling for `omp_scaling.png`: run L = 2048 with 1, 2, 4, 8 and 16 threads. `OMP_NUM_THREADS=$T`
written before the command sets the thread count just for that command. Line 42 is blank.

### Chunk 20 (lines 43 to 46)

```bash
# 16-thread baseline at the GPU sizes (cpu_vs_gpu.png); L=2048 is already covered above.
for L in 1024 4096 8192; do
    OMP_NUM_THREADS=16 ./bin/cpu_omp --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
done
```

The 16-thread runs at L = 1024, 4096 and 8192, which together with the L = 2048 run above give the CPU line
of `cpu_vs_gpu.png`.

## Questions the professor might ask

1. **Why request 16 cores if the first run uses only 1 thread?**
   All runs of the scaling study must happen on the same node with the same reserved cores, so the
   comparison is fair. The job therefore reserves the maximum it needs.
2. **Why pin the threads?**
   Pinned threads keep their data in the caches of their own core. Unpinned threads can be moved, which
   makes timings noisy and usually slower.
3. **Why compile inside the job and not on the login node?**
   The compute node may have a different CPU than the login node, and compiling there guarantees the
   binary matches the loaded modules on that node. It takes only a few seconds.
4. **Why keep the job under 15 minutes?**
   Short jobs can be backfilled into gaps in the schedule, so they usually start much sooner.
