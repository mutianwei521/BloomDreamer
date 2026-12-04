#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_enclosure.py — trajectory vs TRUE bloom field comparison.
Panel layout per episode: true bloom heatmap + threshold contour (the actual
outbreak boundary) + the boat's real trajectory overlaid; quantifies what
fraction of the local bloom patch lies inside the trajectory's convex hull.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm
_fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family'] = 'Noto Sans CJK SC'
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

CMAP = LinearSegmentedColormap.from_list(
    'water_bloom', ['#173b5e', '#1d5c86', '#2b8aa5', '#8fd08a', '#4caf50', '#1a9641'])

EPISODES = [
    ('/root/dual_rssm_data/scr17_gen17d.npz', 0, 'gen17d ep0 (稳定王 4/4)'),
    ('/root/dual_rssm_data/scr17_gen17d.npz', 1, 'gen17d ep1'),
    ('/root/dual_rssm_data/scr17_gen17d.npz', 2, 'gen17d ep2'),
    ('/root/dual_rssm_data/scr17_gen17d.npz', 3, 'gen17d ep3'),
    ('/root/dual_rssm_data/scr17_gen17f.npz', 1, 'gen17f ep1 (22.5圈 峰值)'),
    ('/root/dual_rssm_data/final_gen15a.npz', 5, 'gen15a ep5 (4.8圈)'),
]


def enclose_metric(x, y, field, xs, ys, thr=0.5):
    """fraction of the LOCAL bloom patch inside the trajectory convex hull"""
    pts = np.stack([x, y], 1)
    hull = ConvexHull(pts)
    poly = MplPath(pts[hull.vertices])
    # bloom pixels near the action (within 90 m of trajectory centroid)
    cx, cy = x.mean(), y.mean()
    X, Y = np.meshgrid(xs, ys)
    near = (np.hypot(X - cx, Y - cy) < 90.0) & (field >= thr) & ~np.isnan(field)
    if near.sum() < 5:
        return float('nan'), 0
    inside = poly.contains_points(np.stack([X[near], Y[near]], 1))
    frac = inside.mean()
    return frac, near.sum()


fig, axes = plt.subplots(2, 3, figsize=(19, 10.6))
records = []
for ax, (path, i, title) in zip(axes.flat, EPISODES):
    z = np.load(path)
    e, f = z[f'ep{i}'], z.get(f'f{i}')
    x, y, yaw = e[:, 0], e[:, 1], e[:, 2]
    n = len(x)
    seg = np.hypot(np.diff(x), np.diff(y)).sum()
    ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
    laps = np.diff(ang).sum() / (2 * np.pi)
    if f is not None:
        fx, fy = z['fx'], z['fy']
        ax.imshow(f, origin='lower', extent=(fx[0], fx[-1], fy[0], fy[-1]),
                  cmap=CMAP, aspect='auto', vmin=0,
                  vmax=np.nanpercentile(f, 99), alpha=0.92)
        cs = ax.contour(fx, fy, np.nan_to_num(f), levels=[0.5],
                        colors='#ff2d55', linewidths=2.2)
        ax.clabel(cs, fmt={0.5: '爆发边界'}, fontsize=8)
    frac, npix = enclose_metric(x, y, f, z['fx'], z['fy'])
    # trajectory colored by time
    sc = ax.scatter(x[::6], y[::6], c=np.arange(n)[::6], cmap='plasma',
                    s=5, linewidths=0)
    ax.plot(x[0], y[0], '*', color='white', ms=17, mec='black', zorder=6)
    ax.set_title(f"{title}\n航程 {seg:.0f} m · {abs(laps):.1f} 圈 · 圈住蓝藻 {frac*100:.0f}%",
                 fontsize=11.5)
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
    records.append((title, seg, laps, frac))

fig.suptitle('轨迹 vs 蓝藻真实分布 —— 无人船是否真的把爆发区域圈出来了？', fontsize=16, y=0.995)
fig.tight_layout()
out = '/root/verify_enclosure.png'
fig.savefig(out, dpi=125)
plt.close(fig)
print('saved', out)
for t, s_, l_, f_ in records:
    print(f'{t}: path {s_:.0f}m laps {l_:+.1f} enclosed {f_*100:.0f}%')
