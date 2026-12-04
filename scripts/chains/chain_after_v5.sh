#!/usr/bin/env bash
# Wait for v5.1 to finish, then run 20-ep baselines (gen17d + expert)
while true; do
  if grep -aq "HIER_EVAL_DONE" /root/hier_eval.log 2>/dev/null; then break; fi
  sleep 60
done
sleep 10
bash /mnt/d/usv_staging/run_baseline20.sh
