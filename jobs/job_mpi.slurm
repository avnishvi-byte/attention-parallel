#!/bin/bash
#SBATCH --job-name=attn_mpi
#SBATCH --account=anakano_429
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:v100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:14:00
#SBATCH --output=results/job_mpi_%j.out

# Discovery GPU nodes have at most 2 A100/A40/V100 GPUs, so 4 GPUs means 2 nodes x 2 GPUs.
# V100 nodes are used because the A100 nodes were fully booked; the job detects sm_70 itself.
# P=1 and P=2 run inside the first node; P=4 spans both nodes.
# Slurm reads the #SBATCH lines above before any variable exists, so if you change the
# account, partition or GPU type, edit them there too (or pass them to sbatch, which wins).
ACCOUNT=anakano_429
PARTITION=gpu
GPU_TYPE=v100
# Placeholder module names: confirm them on Discovery with `module avail` / `module spider openmpi`.
MODULES="gcc cuda openmpi"
CSV=results/results.csv
D=64
REPS=10

cd "$SLURM_SUBMIT_DIR"
mkdir -p results
module purge
module load $MODULES

echo "account=$ACCOUNT partition=$PARTITION gpu=$GPU_TYPE nodes=$SLURM_JOB_NODELIST"
hostname
nvidia-smi
lscpu

CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
ARCH="sm_${CAP:-80}"
echo "Building for $ARCH"
make -B mpi ARCH="$ARCH" || exit 1

# --map-by ppr:2:node puts 2 ranks on each node. If mpirun does not work on Discovery,
# try: srun --nodes=<N> --ntasks=<P> --ntasks-per-node=<P/N> ./bin/mpi_gpu ...
for L in 4096 8192; do
    mpirun -np 1 ./bin/mpi_gpu --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
    mpirun -np 2 --map-by ppr:2:node ./bin/mpi_gpu --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
    mpirun -np 4 --map-by ppr:2:node ./bin/mpi_gpu --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
done
