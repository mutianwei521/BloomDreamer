#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prep_mask.py — rasterize the Lac de Madine OSM outline on the SAME 512x512
grid used by the gazebo madine terrain (same mercator projection, same
centroid-centered crop), so bloom-field coordinates == gazebo world coordinates.

Writes: bloom_field/data/madine_mask.npy (bool, row 0 = north)
        bloom_field/data/grid_meta.json (dx, N, center lon/lat)

Run inside WSL:  python3 /mnt/d/usv_staging/bloom_ws/src/bloom_field/prep/prep_mask.py
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

# --- tile grid geometry (zoom 13, x 4222..4229, y 2808..2823), as in the build
TILE_Z, X0, X1, Y0, Y1 = 13, 4222, 4229, 2808, 2823
W, H = (X1 - X0 + 1) * 256, (Y1 - Y0 + 1) * 256
CROP = 512

POLY_JSON = '/root/madine/madine_poly.json'
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                       'bloom_field', 'data')


def tile2lon(x, z):
    return x / 2 ** z * 360.0 - 180.0


def tile2lat(y, z):
    n = math.pi - 2 * math.pi * y / 2 ** z
    return math.degrees(math.atan(math.sinh(n)))


def main():
    lon0, lon1 = tile2lon(X0, TILE_Z), tile2lon(X1 + 1, TILE_Z)
    lat_top, lat_bot = tile2lat(Y0, TILE_Z), tile2lat(Y1 + 1, TILE_Z)
    lat_c = 0.5 * (lat_top + lat_bot)
    dx = 40075016.686 * math.cos(math.radians(lat_c)) / (2 ** TILE_Z * 256)

    poly = json.load(open(POLY_JSON))['geometry']
    rings = poly['coordinates'] if poly['type'] == 'Polygon' else [poly['coordinates'][0][0]]

    def merc_n(lat):
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    n_top, n_bot = merc_n(lat_top), merc_n(lat_bot)

    def lonlat_to_px(lon, lat):
        x = (lon - lon0) / (lon1 - lon0) * W
        y = (n_top - merc_n(lat)) / (n_top - n_bot) * H
        return x, y

    mimg = Image.new('L', (W, H), 0)
    dr = ImageDraw.Draw(mimg)
    for k, ring in enumerate(rings):
        pts = [tuple(lonlat_to_px(p[0], p[1])) for p in ring]
        dr.polygon(pts, fill=255 if k == 0 else 0)
    mask_full = np.asarray(mimg) > 127

    ys, xs = np.nonzero(mask_full)
    cy_w, cx_w = ys.mean(), xs.mean()
    cx0 = int(round(min(max(cx_w - CROP / 2, 0), W - CROP)))
    cy0 = int(round(min(max(cy_w - CROP / 2, 0), H - CROP)))
    mask = mask_full[cy0:cy0 + CROP, cx0:cx0 + CROP]

    center_lon = lon0 + cx_w / W * (lon1 - lon0)
    n_c = n_top - cy_w / H * (n_top - n_bot)
    center_lat = math.degrees(2 * math.atan(math.exp(n_c)) - math.pi / 2)

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, 'madine_mask.npy'), mask)
    meta = {
        'N': CROP,
        'dx': dx,
        'center_lonlat': [center_lon, center_lat],
        'world_extent_m': CROP * dx,
        'water_cells': int(mask.sum()),
        'water_area_km2': mask.sum() * dx * dx / 1e6,
        'note': 'row 0 = north; world (x,y) ENU meters, origin at lake centroid; '
                'same grid as the gazebo madine terrain heightmap',
    }
    with open(os.path.join(OUT_DIR, 'grid_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    # quick ascii sanity
    sub = mask[::16, ::16]
    for r in sub[:20]:
        print(''.join('#' if b else '.' for b in r))


if __name__ == '__main__':
    sys.exit(main())
