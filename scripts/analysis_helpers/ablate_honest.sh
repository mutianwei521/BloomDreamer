cd /root/dual_rssm_data
for m in ablate_bc_only ablate_no_anchor ablate_single_head ablate_unfreeze ablate_no_bc ablate_short_dream; do
  echo "== $m =="
  python3 analyze_hier.py stat_$m.npz 2>/dev/null | grep -E "honest|success" | head -3
done
