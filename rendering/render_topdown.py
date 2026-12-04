#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""render_topdown.py — full-frame bird's-eye map: blue water, green bloom
belt, boat (oriented triangle) with fading wake searching for the front."""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap

D_SCALE = 4.0

CMAP = LinearSegmentedColormap.from_list(
    'water_bloom', ['#2166ac', '#92c5de', '#ffffbf', '#a6d96a', '#1a9641'])


def boat_poly(x, y, yaw, size=4.0):
    """small boat-shaped triangle pointing along yaw"""
    s = size
    pts = np.array([[1.6, 0], [-1.0, 0.9], [-0.5, 0], [-1.0, -0.9]]) * s
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw), np.cos(yaw)]])
    return (pts @ R.T) + np.array([x, y])


def render(ep_arr, field, xs, ys, out_mp4, stride=2, fps=10):
    x, y, yaw, dobs, ret = ep_arr.T
    d = dobs * D_SCALE
    n = len(x)
    run_ret = np.cumsum(np.diff(np.concatenate([[0], ret])) )

    fig, ax = plt.subplots(figsize=(11, 5.6))
    vmax = np.nanpercentile(field, 99) if field is not None else 1.0
    im = ax.imshow(field, origin='lower', cmap=CMAP, aspect='equal',
                   extent=(xs[0], xs[-1], ys[0], ys[-1]), vmin=0, vmax=vmax,
                   interpolation='bilinear')
    ax.contour(xs, ys, np.nan_to_num(field), levels=1, colors='crimson',
               linewidths=1.6, linestyles='--')
    ax.plot(x[0], y[0], '*', color='white', ms=18, mec='k', zorder=5,
            label='spawn')
    boat = plt.Polygon(boat_poly(x[0], y[0], yaw[0]), closed=True,
                       color='#111111', zorder=6)
    ax.add_patch(boat)
    txt = ax.text(0.02, 0.97, '', transform=ax.transAxes, va='top',
                  fontsize=10, color='white',
                  bbox=dict(fc='black', alpha=0.45, ec='none'))
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.legend(loc='upper right', fontsize=9)
    tot = ret[-1] / n

    # precompute fading wake segments (draw every stride for speed)
    frames = list(range(0, n, stride))
    wake_segs = []

    def update(k):
        while wake_segs:
            s = wake_segs.pop()
            s.remove()
        lo = max(0, k - 90)                     # wake window ~90 steps
        for i in range(lo, k, max(1, (k - lo) // 24 or 1)):
            alpha = 0.15 + 0.85 * (i - lo) / max(1, k - lo)
            s, = ax.plot(x[i:i + 2], y[i:i + 2], '-', color='white',
                         lw=2.2, alpha=alpha, zorder=4)
            wake_segs.append(s)
        boat.set_xy(boat_poly(x[k], y[k], yaw[k]))
        txt.set_text(f'step {k}/{n}   dist to front {d[k]:+.1f} m   '
                     f'return {run_ret[k]:+.0f}   (ep total {tot:+.2f}/step)')
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(out_mp4, writer=FFMpegWriter(fps=fps), dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='/root/dual_rssm_data/anim_log.npz')
    ap.add_argument('--out-dir', default='/mnt/d/USV具身20261013/bloom_env_out/anim')
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--eps', default='1,3',
                    help='episode indices to render (comma separated)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    z = np.load(args.log)
    fx, fy = z['fx'], z['fy']
    for i in [int(s) for s in args.eps.split(',')]:
        e = z[f'ep{i}']
        f = z.get(f'f{i}')
        tot = e[-1, 4] / len(e)
        tag = 'good' if tot > -5 else 'bad'
        out = f'{args.out_dir}/topdown_ep{i}_{tag}.mp4'
        render(e, f, fx, fy, out, stride=args.stride)
        print(f'rendered {out} ({tot:+.2f}/step)', flush=True)
    print('TOPDOWN_DONE', flush=True)


if __name__ == '__main__':
    main()
