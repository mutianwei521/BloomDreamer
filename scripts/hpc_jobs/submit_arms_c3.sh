#!/usr/bin/env bash
WM=/data/home/YOUR_ACCOUNT/usv_dreamer/results/wm15_1741472/dual_rssm.pt/dual_rssm.pt
for s in 1301 1302; do
  cat > /tmp/armc2_$s.sh <<EOJ
#!/bin/bash
#SBATCH --job-name=usv_c3b_$s
#SBATCH --partition=gpu_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/data/home/YOUR_ACCOUNT/usv_dreamer/logs/c3b_${s}_%j.out
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate dhn_gpu
D=/data/home/YOUR_ACCOUNT/usv_dreamer
OUT=\$D/results/c3b_${s}_\$SLURM_JOB_ID
mkdir -p "\$OUT"
cd \$D/code
python dreamer_server.py \
  --ckpt $WM --data ../data/datasetC2.npz \
  --warm ../data/gen17d_best.pt \
  --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 \
  --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 \
  --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 --seed $s \
  --out \$OUT
echo ARM_C3B_DONE
EOJ
  scp -q /tmp/armc2_$s.sh 5090:usv_dreamer/jobs/
  ssh -o BatchMode=yes 5090 "sbatch ~/usv_dreamer/jobs/armc2_$s.sh"
done
