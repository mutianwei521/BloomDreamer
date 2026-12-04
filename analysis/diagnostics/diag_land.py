#!/usr/bin/env python3
"""diag_land.py — what fraction of the trajectory sits on/next to LAND
(NaN cells in field snapshot) vs inside bloom? Separates wall-following
from patch-circling."""
import sys
import numpy as np


def main(path):
    z = np.load(path)
    fx, fy = z['fx'], z['fy']
    dx = fx[1] - fx[0]; dy = fy[1] - fy[0]
    i = 0
    while f'ep{i}' in z.files:
        e, f = z[f'ep{i}'], z.get(f'f{i}')
        x, y, ds = e[:, 0], e[:, 1], e[:, 4]
        if f is None:
            i += 1; continue
        land = np.isnan(f)
        # nearest cell for each trajectory point
        ix = np.clip(((x - fx[0]) / dx).round().astype(int), 0, len(fx) - 1)
        iy = np.clip(((y - fy[0]) / dy).round().astype(int), 0, len(fy) - 1)
        on_land = land[iy, ix].mean() * 100
        # dilate land by 1 cell (~6 m)
        ld = land.copy()
        ld[1:, :] |= land[:-1, :]; ld[:-1, :] |= land[1:, :]
        ld[:, 1:] |= land[:, :-1]; ld[:, :-1] |= land[:, 1:]
        near_land = ld[iy, ix].mean() * 100
        in_bloom = (f[iy, ix] >= 0.5).mean() * 100
        print(f'ep{i}: |d_signed|<3m {(np.abs(ds) < 3).mean() * 100:4.0f}%  '
              f'on-land {on_land:4.0f}%  near-land(6m) {near_land:4.0f}%  '
              f'in-bloom {in_bloom:4.0f}%')
        i += 1


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1
         else '/root/dual_rssm_data/stat_hierarchical.npz')
