#!/usr/bin/env python3
"""render_fig3.py — redraw Figure 3 with verified data:
(A) random vs expert vs full-system trajectories over true fields
(B) single-head ablation (reward hacking) vs full recipe (honest containment)"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

CMAP = LinearSegmentedColormap.from_list(
    'wb', ['#173b5e', '#1d5c86', '#2b8aa5', '#8fd08a', '#4caf50', '#1a9641'])
D = '/root/dual_rssm_data/'


def enclose(x, y, f, fx, fy):
    X, Y = np.meshgrid(fx, fy)
    pts = np.stack([x, y], 1)
    hull = ConvexHull(pts)
    poly = MplPath(pts[hull.vertices])
    cx, cy = x.mean(), y.mean()
    near = (np.hypot(X - cx, Y - cy) < 90.0) & (f >= 0.5) & ~np.isnan(f)
    if near.sum() < 5:
        return float('nan')
    return poly.contains_points(np.stack([X[near], Y[near]], 1)).mean()


def panel(ax, npz, i, title):
    z = np.load(D + npz)
    e, f = z[f'ep{i}'], z.get(f'f{i}')
    x, y = e[:, 0], e[:, 1]
    if f is not None:
        ax.imshow(f, origin='lower', extent=(z['fx'][0], z['fx'][-1],
                  z['fy'][0], z['fy'][-1]), cmap=CMAP, aspect='auto',
                  vmin=0, vmax=np.nanpercentile(f, 99), alpha=0.9)
        ax.contour(z['fx'], z['fy'], np.nan_to_num(f), levels=[0.5],
                   colors='#ff2d55', linewidths=1.6)
    n = len(x)
    ax.scatter(x[::6], y[::6], c=np.arange(n)[::6], cmap='plasma',
               s=4, linewidths=0)
    ax.plot(x[0], y[0], '*', color='white', ms=13, mec='black', zorder=6)
    try:
        h = ConvexHull(np.stack([x, y], 1))
        ax.plot(np.append(x[h.vertices], x[h.vertices][0]),
                np.append(y[h.vertices], y[h.vertices][0]), 'w--', lw=1.1)
        frac = enclose(x, y, f, z['fx'], z['fy'])
        t = f'{title}\n圈定 {frac * 100:.0f}%'
    except Exception:
        t = title
    ax.set_title(t, fontsize=10.5)
    ax.set_xlabel('x [m]', fontsize=9); ax.set_ylabel('y [m]', fontsize=9)


fig, axes = plt.subplots(2, 3, figsize=(19, 11))
panel(axes[0, 0], 'snap_random.npz', 0, 'Random policy')
panel(axes[0, 1], 'stat20_expert.npz', 3, 'Privileged expert (gradient queries)')
panel(axes[0, 2], 'stat_hier_v4.npz', 14, 'Full system (champB + wrapper)')
panel(axes[1, 0], 'stat_ablate_single_head.npz', 0,
      'Single-head ablation: reward hacking')
panel(axes[1, 1], 'stat_ablate_single_head.npz', 3, 'Single-head ablation (another mission)')
panel(axes[1, 2], 'stat20_gen17d.npz', 0, 'Full recipe (5-head ensemble)')
fig.suptitle('Baselines and reward-ensemble ablation — trajectories vs ground-truth bloom fields (honest containment)',
             fontsize=14, y=0.995)
fig.tight_layout()
fig.savefig('/root/fig3_new.png', dpi=125)
print('saved /root/fig3_new.png')
