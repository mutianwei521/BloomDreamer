#!/usr/bin/env python3
"""render_v31.py — 2x5 grid: trajectory over true field, per episode."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

CMAP = LinearSegmentedColormap.from_list(
    'wb', ['#173b5e', '#1d5c86', '#2b8aa5', '#8fd08a', '#4caf50', '#1a9641'])

z = np.load('/root/dual_rssm_data/stat_hierarchical.npz')
fx, fy = z['fx'], z['fy']
fig, axes = plt.subplots(2, 5, figsize=(24, 9))
for i, ax in enumerate(axes.flat):
    e, f = z[f'ep{i}'], z.get(f'f{i}')
    x, y = e[:, 0], e[:, 1]
    if f is not None:
        ax.imshow(f, origin='lower', extent=(fx[0], fx[-1], fy[0], fy[-1]),
                  cmap=CMAP, aspect='auto', vmin=0,
                  vmax=np.nanpercentile(f, 99), alpha=0.9)
    ax.scatter(x[::6], y[::6], c=np.arange(len(x))[::6], cmap='plasma',
               s=4, linewidths=0)
    ax.plot(x[0], y[0], '*', color='white', ms=14, mec='black', zorder=6)
    try:
        hull = ConvexHull(np.stack([x, y], 1))
        ax.plot(np.append(x[hull.vertices], x[hull.vertices][0]),
                np.append(y[hull.vertices], y[hull.vertices][0]),
                'w--', lw=1.2, alpha=0.9)
    except Exception:
        pass
    ax.set_xlim(x.min() - 60, x.max() + 60)
    ax.set_ylim(y.min() - 60, y.max() + 60)
    ax.set_title(f'ep{i}')
fig.suptitle('hier v3.1: trajectory vs true bloom field')
fig.tight_layout()
fig.savefig('/root/v31_grid.png', dpi=100)
print('saved /root/v31_grid.png')
