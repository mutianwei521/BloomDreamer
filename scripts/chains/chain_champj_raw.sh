#!/usr/bin/env bash
while ! grep -aq "HIER_EVAL_DONE" /root/hier_eval.log 2>/dev/null; do sleep 60; done
sleep 10
bash /mnt/d/usv_staging/run_champj_raw20.sh
