#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""render_anim.py — turn log_episodes.npz into MP4 animations.

Left panel : concentration field heatmap + front contour + boat trajectory
Right panel: signed distance to the front (meters) over time
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

D_SCALE = 4.0      # obs signed-d was divided by this


def render_one(ep_arr, field, xs, ys, out_mp4, title, stride=2, fps=10):
    x, y, yaw, dobs, ret = ep_arr.T
    d = dobs * D_SCALE
    n = len(x)

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios': [2, 1]})
    if field is not None:
        im = ax.imshow(field, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]),
                       cmap='YlGn', aspect='auto', vmin=0,
                       vmax=np.nanpercentile(field, 99))
        plt.colorbar(im, ax=ax, label='bloom concentration', shrink=0.85)
        cs = ax.contour(xs, ys, np.nan_to_num(field), levels=1,
                        colors='crimson', linewidths=1.2)
    trail, = ax.plot([], [], '-', color='royalblue', lw=2)
    boat, = ax.plot([], [], 'o', color='navy', ms=9)
    ax.plot(x[0], y[0], 's', color='lime', ms=10, mec='k',
            label='spawn')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(title)
    ax.legend(loc='upper right', fontsize=8)

    dl, = ax2.plot([], [], '-', color='darkgreen', lw=1.5)
    ax2.axhline(0, color='crimson', ls='--', lw=1, label='front')
    ax2.set_xlim(0, n)
    ax2.set_ylim(np.min(d) - 1, max(np.max(d), 2) + 1)
    ax2.set_xlabel('step (12 Hz)')
    ax2.set_ylabel('signed dist to front [m]')
    ax2.legend(loc='upper right', fontsize=8)

    frames = range(0, n, stride)

    def update(k):
        trail.set_data(x[:k + 1], y[:k + 1])
        boat.set_data([x[k]], [y[k]])
        dl.set_data(np.arange(k + 1), d[:k + 1])
        return trail, boat, dl

    anim = FuncAnimation(fig, update, frames=frames, blit=True)
    anim.save(out_mp4, writer=FFMpegWriter(fps=fps), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='/root/dual_rssm_data/anim_log.npz')
    ap.add_argument('--out-dir', default='/mnt/d/USV具身20261013/bloom_env_out/anim')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    z = np.load(args.log, allow_pickle=False)
    fx = z['fx'] if 'fx' in z else None
    fy = z['fy'] if 'fy' in z else None
    eps = sorted([(k, z[k]) for k in z.files if k.startswith('ep')],
                 key=lambda kv: int(kv[0][2:]))

    # overview PNG: one row per episode
    m = len(eps)
    fig, axes = plt.subplots(m, 1, figsize=(11, 2.2 * m))
    if m == 1:
        axes = [axes]
    for ax, (k, e) in zip(axes, eps):
        f = z.get(f'f{k[2:]}')
        x, y = e[:, 0], e[:, 1]
        if f is not None:
            ax.imshow(f, origin='lower', extent=(fx[0], fx[-1], fy[0], fy[-1]),
                      cmap='YlGn', aspect='auto', vmin=0,
                      vmax=np.nanpercentile(f, 99))
            ax.contour(fx, fy, np.nan_to_num(f), levels=1, colors='crimson')
        ax.plot(x, y, '-', color='royalblue', lw=1.8)
        ax.plot(x[0], y[0], 's', color='lime', ms=8, mec='k')
        ret = e[-1, 4] / len(e)
        ax.set_title(f'{k}: {ret:+.2f}/step', fontsize=9)
        ax.set_ylabel('y [m]')
    axes[-1].set_xlabel('x [m]')
    fig.suptitle('BC actor trajectories on randomized bloom fronts', y=0.995)
    fig.tight_layout()
    fig.savefig(f'{args.out_dir}/overview_all_episodes.png', dpi=130)
    plt.close(fig)

    for k, e in eps:
        ret = e[-1, 4] / len(e)
        f = z.get(f'f{k[2:]}')
        render_one(e, f, fx, fy,
                   f'{args.out_dir}/{k}_{"good" if ret > -5 else "bad"}.mp4',
                   f'{k}  return {ret:+.2f}/step')
        print(f'rendered {k} ({ret:+.2f}/step)', flush=True)
    print('RENDER_DONE', flush=True)


if __name__ == '__main__':
    main()
