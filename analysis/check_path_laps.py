#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_path_laps.py - READ ONLY.

Containment, laps and path length for every archived file that could be
the source of the Table 2 'Full system' and 'gen17d' rows, to see which
file the quoted laps/path numbers come from."""
import io
import os
import numpy as np
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

R = r'D:\USV具身20261013\bloom_env_out\results_final'
OUT = r'D:\usv_staging\_v4_31\path_laps_report.txt'


def analyse(name):
    z = np.load(os.path.join(R, name))
    keys = z.files
    if 'fx' not in keys:
        return '%-32s  keys %s' % (name, [k for k in keys if not k[:2] in ('ep', 'f0', 'f1', 'f2')][:12])
    fx, fy = z['fx'], z['fy']
    X, Y = np.meshgrid(fx, fy)
    encs, laps, paths, lens = [], [], [], []
    i = 0
    while f'ep{i}' in keys:
        e, f = z[f'ep{i}'], z.get(f'f{i}')
        x, y = e[:, 0].astype(np.float64), e[:, 1].astype(np.float64)
        lens.append(len(x))
        ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
        laps.append(abs(np.diff(ang).sum() / (2 * np.pi)))
        paths.append(float(np.hypot(np.diff(x), np.diff(y)).sum()))
        if f is None:
            encs.append(np.nan); i += 1; continue
        cx, cy = x.mean(), y.mean()
        near = ((np.hypot(X - cx, Y - cy) < 90.0) & (f >= 0.5) & ~np.isnan(f))
        if near.sum() < 5:
            encs.append(np.nan)
        else:
            pts = np.stack([x, y], 1)
            if len(np.unique(pts.round(3), axis=0)) < 3:
                encs.append(np.nan)
            else:
                hull = ConvexHull(pts)
                encs.append(float(MplPath(pts[hull.vertices]).contains_points(
                    np.stack([X[near], Y[near]], 1)).mean()))
        i += 1
    encs = np.array(encs)
    return ('%-32s n=%2d steps=%d  enc(nan->0) %.1f+-%.1f  succ(no-contact=0) %2d  nan %d | laps %.1f+-%.1f  path %.0f+-%.0f  path(nan dropped) %.0f+-%.0f'
            % (name, i, min(lens), np.nan_to_num(encs).mean() * 100, np.nan_to_num(encs).std() * 100,
               int((np.nan_to_num(encs) >= 0.5).sum()), int(np.isnan(encs).sum()),
               np.mean(laps), np.std(laps), np.mean(paths), np.std(paths),
               np.nanmean(paths), np.nanstd(paths)))


L = []
for fn in sorted(os.listdir(R)):
    if fn.endswith('.npz'):
        L.append(analyse(fn))
io.open(OUT, 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
print('written', len(L))
