#!/usr/bin/env python3
"""Debug: coarse elevation map + connected-component stats for lake detection."""
import math

import numpy as np
from PIL import Image

TILE_Z, X0, X1, Y0, Y1 = 13, 4222, 4229, 2808, 2823
W, H = (X1 - X0 + 1) * 256, (Y1 - Y0 + 1) * 256
img = Image.new("RGB", (W, H))
for tx in range(X0, X1 + 1):
    for ty in range(Y0, Y1 + 1):
        img.paste(Image.open(f"/root/madine/tiles/{tx}_{ty}.png").convert("RGB"),
                  ((tx - X0) * 256, (ty - Y0) * 256))
a = np.asarray(img).astype(np.float32)
hgt = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256.0 - 32768.0

print(f"global min {hgt.min():.1f} max {hgt.max():.1f}")
# histogram in 5m bins to find the lake surface plateau
hist, edges = np.histogram(hgt, bins=np.arange(hgt.min(), hgt.max(), 2.0))
order = np.argsort(hist)[::-1]
print("top elevation bins (center, count):")
for k in order[:8]:
    print(f"  {0.5*(edges[k]+edges[k+1]):7.1f} m  {hist[k]:8d}")

# coarse ASCII map, 48 cols x 32 rows, marking elevation bands
rows, cols = 32, 64
ch = " .:-=+*#%@"
cell = hgt.reshape(rows, H // rows, cols, W // cols).mean(axis=(1, 3))
lo, hi = np.percentile(hgt, [2, 98])
print(f"\nASCII elevation map ({rows}x{cols}), lo {lo:.0f}m hi {hi:.0f}m; water candidates 'v':")
for r in range(rows):
    line = ""
    for c in range(cols):
        v = cell[r, c]
        if v < 241:  # lake level approx, plain is 220-240
            line += "v"
        else:
            t = int(np.clip((v - lo) / (hi - lo), 0, 1) * (len(ch) - 1))
            line += ch[t]
    print(line)

# connected components of <241m
from scipy import ndimage
low = hgt < 241
labels, n = ndimage.label(low)
sizes = ndimage.sum(low, labels, range(1, n + 1))
for k in np.argsort(sizes)[::-1][:5]:
    lab = k + 1
    ys, xs = np.nonzero(labels == lab)
    lat_top = 48.6006  # approximate, only for rough display
    print(f"component size {int(sizes[k]):7d} px, x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}, "
          f"h_min {hgt[labels==lab].min():.1f}, h_med {np.median(hgt[labels==lab]):.1f}")
