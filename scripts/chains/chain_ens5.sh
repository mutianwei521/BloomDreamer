#!/usr/bin/env bash
while ! grep -aq "COLLECT_C_DONE" /root/collect_c.log 2>/dev/null; do sleep 180; done
sleep 10
bash /mnt/d/usv_staging/run_4800e5.sh
