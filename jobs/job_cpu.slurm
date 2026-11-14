#!/bin/bash
#SBATCH --job-name=attn_cpu
#SBATCH --account=anakano_429
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=00:14:00
#SBATCH --output=results/job_cpu_%j.out

# Slurm reads the #SBATCH lines above before any variable exists, so if you change the
# account or partition, edit them there too (or pass them to sbatch, which wins).
ACCOUNT=anakano_429
PARTITION=main
# Placeholder module name: confirm it on Discovery with `module avail` / `module spider gcc`.
MODULES="gcc"
CSV=results/results.csv
D=64
REPS=10

cd "$SLURM_SUBMIT_DIR"
mkdir -p results
module purge
module load $MODULES

echo "account=$ACCOUNT partition=$PARTITION"
hostname
nvidia-smi 2>/dev/null || echo "no GPU on this node"
lscpu

make -B cpu || exit 1
./bin/cpu_omp --demo

export OMP_PROC_BIND=close
export OMP_PLACES=cores

# Thread scaling at L=2048 (omp_scaling.png).
for T in 1 2 4 8 16; do
    OMP_NUM_THREADS=$T ./bin/cpu_omp --L 2048 --d "$D" --reps "$REPS" --csv "$CSV"
done

# 16-thread baseline at the GPU sizes (cpu_vs_gpu.png); L=2048 is already covered above.
for L in 1024 4096 8192; do
    OMP_NUM_THREADS=16 ./bin/cpu_omp --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
done
