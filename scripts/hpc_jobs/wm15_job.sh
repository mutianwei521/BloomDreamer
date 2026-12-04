#!/bin/bash
#SBATCH --job-name=usv_wm15
#SBATCH --partition=gpu_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/data/home/YOUR_ACCOUNT/usv_dreamer/logs/wm15_%j.out
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate dhn_gpu
D=/data/home/YOUR_ACCOUNT/usv_dreamer
OUT=$D/results/wm15_$SLURM_JOB_ID
mkdir -p "$OUT"
cd $D/code
python train_dual_rssm.py --data ../data/datasetC2.npz --epochs 150 --out $OUT/dual_rssm.pt
echo WM15_DONE
