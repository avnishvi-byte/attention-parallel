# jobs/job_mpi.slurm

**What this file is for:** the Slurm batch job for the multi-GPU version. It reserves 2 nodes with 2 GPUs
each, builds `bin/mpi_gpu`, and runs it with 1, 2 and 4 GPUs for L = 4096 and 8192. The results feed
`mpi_scaling.png` and the performance model.

**Why two nodes:** the project description asked for 4 GPUs on one node, but Discovery's A100, A40 and V100
nodes have at most 2 GPUs each. So P = 1 and P = 2 run inside the first node, and P = 4 uses both nodes.
This also makes the model test more interesting: the model is calibrated at P = 2 (inside one node) and has
to predict P = 4 (across the network).

**Why V100:** the job first asked for A100 nodes, but no two A100 nodes were free at the same time, so it was
switched to V100 nodes (several were idle). The job detects the GPU type itself and builds for `sm_70`.

**Submit from the project folder:** `sbatch jobs/job_mpi.slurm`.

## The code, chunk by chunk

### Chunk 1 (line 1)

```bash
#!/bin/bash
```

Run the script with bash.

### Chunk 2 (line 2)

```bash
#SBATCH --job-name=attn_mpi
```

`--job-name=attn_mpi`: the name shown in `squeue`.

### Chunk 3 (line 3)

```bash
#SBATCH --account=anakano_429
```

`--account=anakano_429`: the course allocation that is charged.

### Chunk 4 (line 4)

```bash
#SBATCH --partition=gpu
```

`--partition=gpu`: the partition with GPU nodes.

### Chunk 5 (line 5)

```bash
#SBATCH --nodes=2
```

`--nodes=2`: two separate machines.

### Chunk 6 (line 6)

```bash
#SBATCH --ntasks-per-node=2
```

`--ntasks-per-node=2`: two MPI processes per node, one for each GPU, so 4 tasks in total.

### Chunk 7 (line 7)

```bash
#SBATCH --gres=gpu:v100:2
```

`--gres=gpu:v100:2`: 2 V100 GPUs **per node** (gres is counted per node), so 4 GPUs in total.

### Chunk 8 (line 8)

```bash
#SBATCH --cpus-per-task=4
```

`--cpus-per-task=4`: 4 cores for each MPI process.

### Chunk 9 (line 9)

```bash
#SBATCH --mem=32G
```

`--mem=32G`: 32 GB of host memory per node.

### Chunk 10 (line 10)

```bash
#SBATCH --time=00:14:00
```

`--time=00:14:00`: a 14-minute limit, so the job schedules quickly.

### Chunk 11 (lines 11 to 12)

```bash
#SBATCH --output=results/job_mpi_%j.out

```

`--output=results/job_mpi_%j.out`: the log file, `%j` is the job number. Line 12 is blank.

### Chunk 12 (lines 13 to 15)

```bash
# Discovery GPU nodes have at most 2 A100/A40/V100 GPUs, so 4 GPUs means 2 nodes x 2 GPUs.
# V100 nodes are used because the A100 nodes were fully booked; the job detects sm_70 itself.
# P=1 and P=2 run inside the first node; P=4 spans both nodes.
```

The comment records why the job uses 2 nodes x 2 GPUs, why it uses V100s, and where each run happens.

### Chunk 13 (lines 16 to 20)

```bash
# Slurm reads the #SBATCH lines above before any variable exists, so if you change the
# account, partition or GPU type, edit them there too (or pass them to sbatch, which wins).
ACCOUNT=anakano_429
PARTITION=gpu
GPU_TYPE=v100
```

The same readable copies of the Slurm settings as in the other jobs. `#SBATCH` lines cannot use variables,
so keep both places in sync when changing them.

### Chunk 14 (lines 21 to 22)

```bash
# Placeholder module names: confirm them on Discovery with `module avail` / `module spider openmpi`.
MODULES="gcc cuda openmpi"
```

`MODULES="gcc cuda openmpi"`: compiler, CUDA toolkit and an MPI library (which provides `mpicxx` and
`mpirun`). Placeholders: confirm with `module avail` or `module spider openmpi` on Discovery. The CUDA and
MPI modules must be compatible with the same gcc.

### Chunk 15 (lines 23 to 26)

```bash
CSV=results/results.csv
D=64
REPS=10

```

Results file, head dimension, repetitions. Line 26 is blank.

### Chunk 16 (lines 27 to 31)

```bash
cd "$SLURM_SUBMIT_DIR"
mkdir -p results
module purge
module load $MODULES

```

Go to the project folder, make sure `results/` exists, clean module environment, load the modules. Line 31
is blank.

### Chunk 17 (lines 32 to 36)

```bash
echo "account=$ACCOUNT partition=$PARTITION gpu=$GPU_TYPE nodes=$SLURM_JOB_NODELIST"
hostname
nvidia-smi
lscpu

```

Log the run conditions. `$SLURM_JOB_NODELIST` lists the two nodes Slurm assigned. `hostname`, `nvidia-smi`
and `lscpu` run on the first node only (the batch script itself runs there). Line 36 is blank.

### Chunk 18 (lines 37 to 41)

```bash
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
ARCH="sm_${CAP:-80}"
echo "Building for $ARCH"
make -B mpi ARCH="$ARCH" || exit 1

```

Detect the GPU architecture, as in `job_gpu.slurm`, and build the MPI program (`make -B mpi` also builds
`kernels.o` with `nvcc`). Stop if the build fails. Line 41 is blank.

### Chunk 19 (lines 42 to 43)

```bash
# --map-by ppr:2:node puts 2 ranks on each node. If mpirun does not work on Discovery,
# try: srun --nodes=<N> --ntasks=<P> --ntasks-per-node=<P/N> ./bin/mpi_gpu ...
```

The comment explains the launch option and gives a fallback. If `mpirun` does not work with Discovery's MPI
setup, Slurm's own launcher `srun` can start the ranks instead.

### Chunk 20 (lines 44 to 45)

```bash
for L in 4096 8192; do
    mpirun -np 1 ./bin/mpi_gpu --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
```

For each L: first the 1 GPU run. `mpirun -np 1` starts a single rank on the first node. Its time is the
baseline for the speedup and the `T_compute(1 GPU)` of the model.

### Chunk 21 (line 46)

```bash
    mpirun -np 2 --map-by ppr:2:node ./bin/mpi_gpu --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
```

2 GPUs: `--map-by ppr:2:node` means "2 processes per resource, where the resource is a node", so both ranks
start on the first node and use its 2 GPUs.

### Chunk 22 (lines 47 to 48)

```bash
    mpirun -np 4 --map-by ppr:2:node ./bin/mpi_gpu --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
done
```

4 GPUs: with the same mapping, ranks 0 and 1 go to the first node and ranks 2 and 3 to the second. Each rank
picks the GPU matching its local rank. Line 48 ends the loop.

## Questions the professor might ask

1. **How does each rank know which GPU to use?**
   `main_mpi.cpp` finds the rank's number within its node (0 or 1) and uses that GPU. The `--gres` request
   makes both GPUs of each node visible to the job.
2. **Why measure P = 1 with the MPI program and not reuse the gpu_tiled time?**
   The MPI program at P = 1 runs the same code path (including the Allgather, which then just copies
   locally), so the speedup compares like with like.
3. **Why might P = 4 scale worse than P = 2?**
   At P = 4 the Allgather crosses the network between nodes, which is slower than communication inside a
   node, while the compute per GPU becomes very small. Communication then takes a larger share of the time.
4. **Why does `ppr:2:node` matter for P = 2?**
   Without it, MPI might place the two ranks on different nodes. Keeping them on one node makes the P = 2
   point an intra-node measurement, which is what the model is calibrated on.
