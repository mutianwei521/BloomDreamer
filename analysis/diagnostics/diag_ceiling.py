#!/usr/bin/env python3
"""diag_ceiling.py — per-episode containment CEILING from field snapshots.
For each episode's local bloom (within 90m of trajectory centroid), the best
any convex trajectory can do = fraction of those pixels inside the bloom's
own convex hull (patch convexity). Distinguishes policy failure from
metric cap."""
import sys
import numpy as np
from scipy.spatial import ConvexHull
from scipy import ndimage
from matplotlib.path import Path as MplPath


def main(path):
    z = np.load(path)
    fx, fy = z['fx'], z['fy']
    i = 0
    while f'ep{i}' in z.files:
        e, f = z[f'ep{i}'], z.get(f'f{i}')
        if f is None:
            print(f'ep{i}: no field'); i += 1; continue
        x, y = e[:, 0], e[:, 1]
        cx, cy = x.mean(), y.mean()
        X, Y = np.meshgrid(fx, fy)
        near = ((np.hypot(X - cx, Y - cy) < 90.0)
                & (f >= 0.5) & ~np.isnan(f))
        if near.sum() < 5:
            print(f'ep{i}: no bloom near centroid'); i += 1; continue
        P = np.stack([X[near], Y[near]], 1)
        hull = ConvexHull(P)
        poly = MplPath(P[hull.vertices])
        ceil = poly.contains_points(P).mean()
        # connected components: biggest component share
        lbl, n = ndimage.label(near)
        sizes = ndimage.sum(near, lbl, range(1, n + 1))
        biggest = sizes.max() / sizes.sum() if n else 1.0
        # span of the local bloom
        w = P[:, 0].max() - P[:, 0].min()
        h = P[:, 1].max() - P[:, 1].min()
        print(f'ep{i}: bloom_px {near.sum():4d}  convexity_ceiling '
              f'{ceil * 100:5.1f}%  components {n} '
              f'(biggest {biggest * 100:.0f}%)  span {w:.0f}x{h:.0f} m')
        i += 1


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1
         else '/root/dual_rssm_data/stat_gen17d.npz')
