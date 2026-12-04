cd /root/dual_rssm_data
for s in 1301 1302; do
  echo "===== obsC_$s ====="
  python3 analyze_hier.py screen_obsC_$s.npz > /root/an_c3_$s.txt 2>&1
  grep -E "honest|success" /root/an_c3_$s.txt | head -3
  grep -c "per-ep" /root/an_c3_$s.txt
done
