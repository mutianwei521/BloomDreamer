#!/usr/bin/env bash
while ! grep -aq "RUN4800B_DONE" /root/run4800b.log 2>/dev/null; do sleep 120; done
sleep 5
cd /root/dual_rssm_data
python3 analyze_hier.py stat_4800_wrap600.npz > /root/an_4800b.txt 2>&1
cp stat_4800_prog.npz stat_4800_expert.npz stat_4800_wrap600.npz "/mnt/d/USV具身20261013/bloom_env_out/results_final/" 2>/dev/null
echo ANALYSIS_READY
tail -12 /root/an_4800b.txt
