#!/usr/bin/env python3
"""analyze_hier.py — post-hoc containment stats for eval_hierarchical output.
Same enclose_metric as verify_enclosure.py (convex hull of trajectory vs
true field snapshot). Prints per-episode + aggregate."""
import sys
import numpy as np
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath


def enclose_metric(x, y, field, xs, ys, thr=0.5):
    pts = np.stack([x, y], 1)
    if len(np.unique(pts.round(3), axis=0)) < 3:
        return float('nan'), 0
    hull = ConvexHull(pts)
    poly = MplPath(pts[hull.vertices])
    cx, cy = x.mean(), y.mean()
    X, Y = np.meshgrid(xs, ys)
    near = ((np.hypot(X - cx, Y - cy) < 90.0) & (field >= thr)
            & ~np.isnan(field))
    if near.sum() < 5:
        return float('nan'), int(near.sum())
    frac = poly.contains_points(
        np.stack([X[near], Y[near]], 1)).mean()
    return frac, int(near.sum())


def main(path):
    z = np.load(path)
    fx, fy = z['fx'], z['fy']
    encs, rets, laps, pathlens = [], [], [], []
    i = 0
    while f'ep{i}' in z.files:
        e = z[f'ep{i}']
        f = z.get(f'f{i}')
        x, y = e[:, 0], e[:, 1]
        if len(np.unique(np.stack([x, y], 1).round(3), axis=0)) < 3:
            print(f'ep{i}: DEGENERATE (stuck) -> 0%')
            encs.append(0.0); laps.append(0.0)
            pathlens.append(0.0)
            i += 1
            continue
        ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
        lap = abs(np.diff(ang).sum() / (2 * np.pi))
        if f is not None:
            frac, npix = enclose_metric(x, y, f, fx, fy)
        else:
            frac, npix = float('nan'), 0
        seg = float(np.hypot(np.diff(x), np.diff(y)).sum())
        print(f'ep{i}: laps {lap:5.2f}  path {seg:6.0f} m  '
              f'bloom_px {npix:5d}  enclosed {frac * 100:5.1f}%')
        encs.append(frac); laps.append(lap); pathlens.append(seg)
        i += 1
    encs = np.array(encs, dtype=float)
    n = len(encs)
    nfail = int(np.isnan(encs).sum())
    strict = encs[~np.isnan(encs)]
    honest = np.where(np.isnan(encs), 0.0, encs)
    print('\n==== AGGREGATE (n=%d, %d no-contact failures) ===='
          % (n, nfail))
    print(f'containment (failures dropped): '
          f'{strict.mean() * 100:.1f}% +/- {strict.std() * 100:.1f}%')
    print(f'containment (failures = 0, honest): '
          f'{honest.mean() * 100:.1f}% +/- {honest.std() * 100:.1f}%')
    print(f'success >=50%: {int((honest >= 0.5).sum()):.0f}/{n}')
    print(f'success >=70%: {int((honest >= 0.7).sum()):.0f}/{n}')
    print(f'laps: {np.mean(laps):.2f} +/- {np.std(laps):.2f}')
    per = ', '.join(f'{e * 100:.0f}' if not np.isnan(e) else 'X'
                    for e in encs)
    print(f'per-ep containment: [{per}]')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1
         else '/root/dual_rssm_data/stat_hierarchical.npz')
