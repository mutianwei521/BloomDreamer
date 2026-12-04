#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull

CMAP = LinearSegmentedColormap.from_list(
    'wb', ['#173b5e', '#1d5c86', '#2b8aa5', '#8fd08a', '#4caf50', '#1a9641'])
z = np.load('/root/dual_rssm_data/stat_hier_v4.npz')
fx, fy = z['fx'], z['fy']
fig, axes = plt.subplots(4, 5, figsize=(26, 17))
for i, ax in enumerate(axes.flat):
    e, f = z[f'ep{i}'], z.get(f'f{i}')
    x, y = e[:, 0], e[:, 1]
    if f is not None:
        ax.imshow(f, origin='lower', extent=(fx[0], fx[-1], fy[0], fy[-1]),
                  cmap=CMAP, aspect='auto', vmin=0,
                  vmax=np.nanpercentile(f, 99), alpha=0.9)
    ax.scatter(x[::6], y[::6], c=np.arange(len(x))[::6], cmap='plasma',
               s=3, linewidths=0)
    ax.plot(x[0], y[0], '*', color='white', ms=12, mec='black', zorder=6)
    try:
        h = ConvexHull(np.stack([x, y], 1))
        ax.plot(np.append(x[h.vertices], x[h.vertices][0]),
                np.append(y[h.vertices], y[h.vertices][0]), 'w--', lw=1)
    except Exception:
        pass
    ax.set_xlim(x.min() - 50, x.max() + 50)
    ax.set_ylim(y.min() - 50, y.max() + 50)
    ax.set_title(f'ep{i}', fontsize=9)
fig.suptitle('v4: champB + wrapper, 20 episodes')
fig.tight_layout()
fig.savefig('/root/v4_grid.png', dpi=95)
print('saved')
