#!/usr/bin/env bash
# Master ③ chain v2: gate every step on file existence
while true; do
  [ -f /root/dual_rssm_data/datasetC2.npz ] && grep -aq "COLLECT_C_DONE" /root/collect_c.log 2>/dev/null && break
  sleep 180
done
sleep 5
python3 -c "import numpy as np; d=np.load('/root/dual_rssm_data/datasetC2.npz'); print('C2 dim', d['obs'].shape)"
scp -q /root/dual_rssm_data/datasetC2.npz 5090:usv_dreamer/data/ || { echo UPLOAD_FAIL; exit 1; }
echo UPLOAD_OK
WMJOB=$(ssh -o BatchMode=yes 5090 "sbatch ~/usv_dreamer/jobs/wm15_job.sh" | awk '{print $NF}')
echo "WM_JOB=$WMJOB"
while [ "$(ssh -o BatchMode=yes 5090 "squeue -u \$USER -h -j $WMJOB | wc -l")" != "0" ]; do sleep 120; done
sleep 5
WMOUT=$(ssh -o BatchMode=yes 5090 "ls -td ~/usv_dreamer/results/wm15_* | head -1")
ssh -o BatchMode=yes 5090 "test -f $WMOUT/dual_rssm.pt" || { echo WM_FAILED; exit 1; }
scp -q "5090:$WMOUT/dual_rssm.pt" /root/dual_rssm_data/server/wm15.pt && echo WM15_LOCAL_OK
WMREMOTE="$WMOUT/dual_rssm.pt"
for s in 1301 1302; do
  cat > /tmp/armc_$s.sh <<EOJ
#!/bin/bash
#SBATCH --job-name=usv_c3_$s
#SBATCH --partition=gpu_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/data/home/YOUR_ACCOUNT/usv_dreamer/logs/c3_${s}_%j.out
source /data/apps/miniforge3/25.11.0-1/etc/profile.d/conda.sh
conda activate dhn_gpu
D=/data/home/YOUR_ACCOUNT/usv_dreamer
OUT=\$D/results/c3_${s}_\$SLURM_JOB_ID
mkdir -p "\$OUT"
cd \$D/code
python dreamer_server.py \
  --ckpt $WMREMOTE --data ../data/datasetC2.npz \
  --warm ../data/gen17d_best.pt \
  --seed-min-ret -60000 --finetune-epochs 100 --actor-lr 3e-5 \
  --rew-min-ret -60000 --bc-init 5000 --bc-min-ret -60000 \
  --dream-epochs 2000 --rounds 10 --bc-anchor 0.7 --seed $s \
  --out \$OUT
echo ARM_DONE
EOJ
  scp -q /tmp/armc_$s.sh 5090:usv_dreamer/jobs/
  ssh -o BatchMode=yes 5090 "sbatch ~/usv_dreamer/jobs/armc_$s.sh"
done
echo CHAIN_WM15B_ALL_SUBMITTED
