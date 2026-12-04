#!/usr/bin/env bash
while ! grep -aq "FINAL20_DONE" /root/champb20.log 2>/dev/null; do sleep 120; done
sleep 10
bash /mnt/d/usv_staging/run_collect_overnight.sh
