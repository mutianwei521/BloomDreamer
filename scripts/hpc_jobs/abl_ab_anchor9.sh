#!/bin/bash
#SBATCH --job-name=usv_ab_anchor9
#SBATCH --partition=gpu_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/data/home/YOUR_ACCOUNT/usv_dreamer/logs/ab_anchor9_%j.out

source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate dhn_gpu
export TMPDIR=/tmp/usv_$SLURM_JOB_ID
mkdir -p "$TMPDIR"

D=/data/home/YOUR_ACCOUNT/usv_dreamer
OUT=$D/results/ab_anchor9_$SLURM_JOB_ID
mkdir -p "$OUT"
echo "=== ab_anchor9 (rounds=10 anchor=0.9) start $(date) ==="
cd $D/code
python dreamer_server.py   --ckpt ../data/wm12.pt   --data ../data/datasetT.npz   --warm ../data/gen17d_best.pt   --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5   --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000   --dream-epochs 2000 --rounds 10 --bc-anchor 0.9 --seed 602   --out $OUT
echo "=== done $(date) ==="
