mkdir -p "/mnt/d/USV具身20261013/bloom_env_out/results_final"
cd /root/dual_rssm_data
for f in stat_hier_v4 stat20_champB stat20_expert stat20_gen17d stat_champB stat_champE stat_champG stat_champH stat_champA stat_hier_v5 stat_v4_3600 stat_hier_v6 stat_hierarchical; do
  if [ -f "$f.npz" ]; then cp "$f.npz" "/mnt/d/USV具身20261013/bloom_env_out/results_final/"; fi
done
ls "/mnt/d/USV具身20261013/bloom_env_out/results_final/"
