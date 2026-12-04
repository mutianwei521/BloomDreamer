#!/usr/bin/env bash
while ! grep -aq "EXPERT4800_DONE" /root/expert4800.log 2>/dev/null; do sleep 120; done
sleep 10
cp /mnt/d/usv_staging/eval_hier.py /root/dual_rssm_data/
bash /mnt/d/usv_staging/run_4800b.sh
