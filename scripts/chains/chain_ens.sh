#!/usr/bin/env bash
while ! grep -aq "RUN4800T_DONE" /root/run4800t.log 2>/dev/null; do sleep 120; done
sleep 10
cp /mnt/d/usv_staging/eval_hier_ens2.py /root/dual_rssm_data/
bash /mnt/d/usv_staging/run_4800e.sh
