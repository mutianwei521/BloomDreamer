cd /root/dual_rssm_data
for f in stat40_gen17d stat20b_gen17d stat_ab_rounds3 stat_ab_anchor0 stat_ab_anchor9; do
  [ -f "$f.npz" ] && cp "$f.npz" "/mnt/d/USV具身20261013/bloom_env_out/results_final/"
done
pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo ARCHIVED_CLEAN
