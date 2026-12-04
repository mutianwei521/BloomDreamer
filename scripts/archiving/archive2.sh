cd /root/dual_rssm_data
for f in stat_champI stat_champJ stat_champK stat_champL stat_champM stat_champN stat20_champJ stat_champJ_v4_20; do
  [ -f "$f.npz" ] && cp "$f.npz" "/mnt/d/USV具身20261013/bloom_env_out/results_final/"
done
ls "/mnt/d/USV具身20261013/bloom_env_out/results_final/" | wc -l
