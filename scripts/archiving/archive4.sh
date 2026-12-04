cd /root/dual_rssm_data
for f in real20_realS real20_realS_v4 real_realR real_realS disturb15_champB snap_random; do
  [ -f "$f.npz" ] && cp "$f.npz" "/mnt/d/USV具身20261013/bloom_env_out/results_final/"
done
echo ARCHIVED
