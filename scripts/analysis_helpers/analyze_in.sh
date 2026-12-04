cd /root/dual_rssm_data
for m in champI champJ champK champL champM champN; do
  echo "== $m =="
  python3 analyze_hier.py stat_$m.npz 2>/dev/null | grep -E "honest|success" | head -3
done
grep -a "RC_champ" /root/screen_in.log | tr -d '\0'
