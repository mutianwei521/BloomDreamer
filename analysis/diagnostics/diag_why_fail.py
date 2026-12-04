#!/usr/bin/env python3
"""diag_why_fail.py v2 — good vs bad episodes: local bloom distance + d signal.
stat_gen17d.npz columns: px, py, yaw, obs[-1] (d/20 clipped), cum_return
stat_hierarchical.npz columns: px, py, cos, sin, d_signed (raw m)"""
import sys
import numpy as np


def main(path, layout):
    z = np.load(path)
    fx, fy = z['fx'], z['fy']
    X, Y = np.meshgrid(fx, fy)
    i = 0
    while f'ep{i}' in z.files:
        e, f = z[f'ep{i}'], z.get(f'f{i}')
        x, y = e[:, 0], e[:, 1]
        dnorm = e[:, 3] if layout == 'stat' else e[:, 4] / 20.0
        if f is None:
            print(f'ep{i}: no field'); i += 1; continue
        cx, cy = x.mean(), y.mean()
        near = ((np.hypot(X - cx, Y - cy) < 90.0)
                & (f >= 0.5) & ~np.isnan(f))
        if near.sum() < 5:
            print(f'ep{i}: no local bloom'); i += 1; continue
        bx, by = X[near].mean(), Y[near].mean()
        dist = np.hypot(x - bx, y - by)
        qs = [dist[q * len(x) // 4:(q + 1) * len(x) // 4].mean()
              for q in range(4)]
        # fraction of steps with |d_norm| >= 0.97 (saturated = far/lost)
        sat = (np.abs(dnorm) >= 0.97).mean() * 100
        print(f'ep{i}: |d|sat {sat:4.0f}%  d_norm mean {dnorm.mean():+.2f}  '
              f'dist-to-LOCAL-bloom Q1..Q4: '
              f'{" ".join(f"{q:5.1f}" for q in qs)}')
        i += 1


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'stat')
