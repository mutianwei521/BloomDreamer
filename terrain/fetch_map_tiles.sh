#!/usr/bin/env bash
# Stitch OSM raster tiles covering the lake for visual comparison.
set -e
mkdir -p /root/madine/osmmap && cd /root/madine/osmmap
rm -f *.png
for x in 4225 4226 4227; do
  for y in 2812 2813 2814; do
    curl -fsSL --max-time 25 -A "USV-sim-setup/1.0" -o "${x}_${y}.png" \
      "https://tile.openstreetmap.org/${x}/${y}.png" || echo "FAIL $x $y"
  done
done
python3 - <<'EOF'
from PIL import Image
W = H = 3 * 256
img = Image.new("RGB", (W, H))
for i, x in enumerate([4225, 4226, 4227]):
    for j, y in enumerate([2812, 2813, 2814]):
        try:
            img.paste(Image.open(f"{x}_{y}.png").convert("RGB"), (i * 256, j * 256))
        except Exception as e:
            print("tile fail", x, y, e)
img.save("/root/madine/osm_map.png")
img.save("/mnt/d/usv_staging/osm_map.png")
print("saved")
EOF
