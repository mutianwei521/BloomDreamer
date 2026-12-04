#!/usr/bin/env bash
# Download AWS Terrain Tiles (terrarium) covering Lac de Madine at its TRUE location
# (48.894-48.940 N, 5.704-5.759 E). Zoom 13.
set -u
mkdir -p /root/madine/tiles
rm -f /root/madine/tiles/*.png
cd /root/madine/tiles
fail=0
for x in $(seq 4222 4229); do
  for y in $(seq 2808 2823); do
    if [ ! -s "${x}_${y}.png" ]; then
      curl -fsSL --max-time 40 -o "${x}_${y}.png" \
        "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/13/${x}/${y}.png" \
        || { echo "FAIL ${x}_${y}"; fail=1; }
    fi
  done
done
echo "downloaded: $(ls -1 | wc -l) tiles"
exit $fail
