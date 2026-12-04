cd /root/dual_rssm_data
for f in stat_champP stat_champQ; do
  [ -f "$f.npz" ] && cp "$f.npz" "/mnt/d/USV具身20261013/bloom_env_out/results_final/"
done
echo ARCHIVED
