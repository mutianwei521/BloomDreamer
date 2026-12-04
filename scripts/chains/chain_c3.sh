#!/usr/bin/env bash
while ! grep -aq "RUN4800E_DONE" /root/run4800e.log 2>/dev/null; do sleep 120; done
sleep 10
bash /mnt/d/usv_staging/run_collect_c.sh
