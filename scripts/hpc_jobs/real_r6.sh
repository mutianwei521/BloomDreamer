#!/bin/bash
#SBATCH --job-name=usv_real_r6
#SBATCH --partition=gpu_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:30:00
#SBATCH --output=/data/home/YOUR_ACCOUNT/usv_dreamer/logs/real_r6_%j.out

source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate dhn_gpu
export TMPDIR=/tmp/usv_$SLURM_JOB_ID
mkdir -p "$TMPDIR"

D=/data/home/YOUR_ACCOUNT/usv_dreamer
OUT=$D/results/real_r6_$SLURM_JOB_ID
mkdir -p "$OUT"

echo "=== usv realistic-field arm r6 start $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_arch_list())"

cd $D/code
python dreamer_server.py \
  --ckpt ../data/wm14.pt \
  --data ../data/datasetBG.npz \
  --warm ../data/champB_best.pt \
  --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 \
  --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 \
  --dream-epochs 2000 --rounds 6 --bc-anchor 0.7 --seed 1206 \
  --out $OUT
echo "=== done $(date) rc=$? ==="
