#!/bin/bash
#SBATCH --job-name=attn_gpu
#SBATCH --account=anakano_429
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:14:00
#SBATCH --output=results/job_gpu_%j.out

# Slurm reads the #SBATCH lines above before any variable exists, so if you change the
# account, partition or GPU type, edit them there too (or pass them to sbatch, which wins).
ACCOUNT=anakano_429
PARTITION=gpu
GPU_TYPE=a100
# Placeholder module names: confirm them on Discovery with `module avail` / `module spider cuda`.
MODULES="gcc cuda"
CSV=results/results.csv
D=64
REPS=10

cd "$SLURM_SUBMIT_DIR"
mkdir -p results
module purge
module load $MODULES

echo "account=$ACCOUNT partition=$PARTITION gpu=$GPU_TYPE"
hostname
nvidia-smi
lscpu

CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
ARCH="sm_${CAP:-80}"
echo "Building for $ARCH"
make -B gpu ARCH="$ARCH" || exit 1

./bin/gpu_attention --demo

for L in 1024 2048 4096 8192; do
    for KERNEL in naive tiled; do
        ./bin/gpu_attention --kernel "$KERNEL" --L "$L" --d "$D" --reps "$REPS" --csv "$CSV"
    done
done

# GPT-2 heads saved by `python analysis/gpt2_heatmap.py extract` (skipped if not copied over yet).
if ls results/gpt2/*.qkv.bin >/dev/null 2>&1; then
    for QKV in results/gpt2/*.qkv.bin; do
        ./bin/gpu_attention --load "$QKV" --causal --reps 1 --dump-probs "${QKV%.qkv.bin}.kernel.bin"
    done
fi
