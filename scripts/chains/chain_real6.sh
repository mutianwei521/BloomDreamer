#!/usr/bin/env bash
while ! grep -aq "REAL_SCREEN_DONE" /root/real_screen.log 2>/dev/null; do sleep 60; done
sleep 10
ARMS="real_r1 real_r2 real_r3 real_r4 real_r5 real_r6" bash /mnt/d/usv_staging/run_real_screen.sh
