cd /root/dual_rssm_data
python3 analyze_hier.py real20_realS.npz 2>/dev/null | grep -A8 "AGGREGATE"
