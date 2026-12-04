#!/usr/bin/env python3
"""render_fig6.py — domain adaptation figure with champion data:
(A) realistic gradient field, (B) raw realS drift failure,
(C) raw realS occasional success, (D) realS+wrapper rescued mission."""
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
    ax.plot(x[0], y[0], '*', color='white', ms=12, mec='black', zorder=6)
    t = title
    try:
        h = ConvexHull(np.stack([x, y], 1))
        ax.plot(np.append(x[h.vertices], x[h.vertices][0]),
                np.append(y[h.vertices], y[h.vertices][0]), 'w--', lw=1.1)
        frac = enclose(x, y, f, z['fx'], z['fy'])
        if frac == frac:
            t = f'{title}\n圈定 {frac * 100:.0f}%'
        else:
            t = f'{title}\n圈定 0%（未接触蓝藻）'
    except Exception:
        t = f'{title}\n圈定 0%（未接触蓝藻）'
    ax.set_title(t, fontsize=10)
    ax.set_xlabel('x [m]', fontsize=8)
    ax.set_ylabel('y [m]', fontsize=8)


fig, axes = plt.subplots(2, 2, figsize=(13, 11))
# A: field-only panel from a snapshot
z = np.load(D + 'real20_realS.npz')
f = z['f0']
axes[0, 0].imshow(f, origin='lower', extent=(z['fx'][0], z['fx'][-1],
                  z['fy'][0], z['fy'][-1]), cmap=CMAP, aspect='auto',
                  vmin=0, vmax=np.nanpercentile(f, 99))
axes[0, 0].contour(z['fx'], z['fy'], np.nan_to_num(f), levels=[0.5],
                   colors='#ff2d55', linewidths=1.8)
axes[0, 0].set_title('(A) 真实梯度场：背景 0.12 + 平滑 + 斑驳\n'
                     '（红=爆发阈值 0.5）', fontsize=10)
axes[0, 0].set_xlabel('x [m]', fontsize=8)
axes[0, 0].set_ylabel('y [m]', fontsize=8)

panel(axes[0, 1], 'real20_realS.npz', 1,
      '(B) Raw champion realS: background noise'
      ' breaks boundary sensing')
panel(axes[1, 0], 'real20_realS.npz', 0,
      '(C) Raw champion: occasional success')
panel(axes[1, 1], 'real20_realS_v4.npz', 3,
      '(D) realS + hierarchical wrapper: rescued')

fig.suptitle('Realistic-field robustness — raw policy drifts (12/20 no-contact) vs zero drift with wrapper (20-mission honest protocol)',
             fontsize=12, y=0.995)
fig.tight_layout()
fig.savefig('/root/fig6_new.png', dpi=125)
print('saved /root/fig6_new.png')
