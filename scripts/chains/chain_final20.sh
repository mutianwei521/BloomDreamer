#!/usr/bin/env bash
while ! grep -aq "SCREEN_DONE" /root/screen_efgh.log 2>/dev/null; do sleep 60; done
sleep 10
bash /mnt/d/usv_staging/run_champb20.sh
