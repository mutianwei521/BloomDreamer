#!/usr/bin/env bash
while ! grep -aq "RUN4800_DONE" /root/run4800.log 2>/dev/null; do sleep 120; done
sleep 10
bash /mnt/d/usv_staging/run_expert4800.sh
