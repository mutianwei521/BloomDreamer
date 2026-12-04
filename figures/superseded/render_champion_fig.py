#!/usr/bin/env python3
"""render_champion_fig.py — Figure: full-system (champB+wrapper) trajectories
vs true bloom fields, from the verified 20-mission run. Shows best, typical,
and one residual failure (honesty panel)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

CMAP = LinearSegmentedColormap.from_list(
    'wb', ['#173b5e', '#1d5c86', '#2b8aa5', '#8fd08a', '#4caf50', '#1a9641'])

z = np.load('/root/dual_rssm_data/stat_hier_v4.npz')
fx, fy = z['fx'], z['fy']
X, Y = np.meshgrid(fx, fy)


def enclose(x, y, f):
    pts = np.stack([x, y], 1)
    hull = ConvexHull(pts)
    poly = MplPath(pts[hull.vertices])
    cx, cy = x.mean(), y.mean()
    near = (np.hypot(X - cx, Y - cy) < 90.0) & (f >= 0.5) & ~np.isnan(f)
    if near.sum() < 5:
        return float('nan')
    return poly.contains_points(np.stack([X[near], Y[near]], 1)).mean()


PANELS = [(13, 'High-quality encirclement'), (7, 'High-quality encirclement'),
          (0, 'Typical success'), (9, 'Multi-patch residual failure'),
          (3, 'Offset-orbit failure'), (11, 'Residual failure (shown honestly)')]

fig, axes = plt.subplots(2, 3, figsize=(19, 10.6))
for ax, (i, title) in zip(axes.flat, PANELS):
    e, f = z[f'ep{i}'], z.get(f'f{i}')
    x, y = e[:, 0], e[:, 1]
    frac = enclose(x, y, f)
    if f is not None:
        ax.imshow(f, origin='lower', extent=(fx[0], fx[-1], fy[0], fy[-1]),
                  cmap=CMAP, aspect='auto', vmin=0,
                  vmax=np.nanpercentile(f, 99), alpha=0.92)
        cs = ax.contour(fx, fy, np.nan_to_num(f), levels=[0.5],
                        colors='#ff2d55', linewidths=2.0)
    n = len(x)
    sc = ax.scatter(x[::6], y[::6], c=np.arange(n)[::6], cmap='plasma',
                    s=5, linewidths=0)
    ax.plot(x[0], y[0], '*', color='white', ms=16, mec='black', zorder=6)
    try:
        h = ConvexHull(np.stack([x, y], 1))
        ax.plot(np.append(x[h.vertices], x[h.vertices][0]),
                np.append(y[h.vertices], y[h.vertices][0]), 'w--', lw=1.4)
    except Exception:
        pass
    seg = float(np.hypot(np.diff(x), np.diff(y)).sum())
    ax.set_title(f'{title}\n实测圈定 {frac * 100:.0f}% · 航程 {seg:.0f} m',
                 fontsize=11.5)
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')

fig.suptitle('Full system (champB + hierarchical deployment wrapper), 20-mission verification sample — '
             'trajectories vs ground-truth bloom fields (failures shown honestly)', fontsize=14, y=0.995)
fig.tight_layout()
fig.savefig('/root/champion_fig.png', dpi=125)
print('saved /root/champion_fig.png')
