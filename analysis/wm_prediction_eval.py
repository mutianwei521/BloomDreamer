#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""wm_prediction_eval.py — world model prediction accuracy evaluation.
Loads a trained Dual-RSSM, runs 15-step imagination from held-out seed
states, and compares predicted vs actual scan observations.
Produces Figure for the paper: prediction error vs horizon step."""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family'] = 'Noto Sans CJK SC'
import sys
sys.path.insert(0, '/root/dual_rssm_data')

from train_dual_rssm import RSSM, mlp
from imagine import load_frozen


def main():
    device = torch.device('cuda')
    wm_path = '/root/dual_rssm_data/server/patches_wm12.pt'
    data_path = '/root/dual_rssm_data/datasetT.npz'

    dyn, dyn_dec, envm, env_dec, _ = load_frozen(wm_path, device)
    ck = torch.load(wm_path, map_location=device, weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size']

    z = np.load(data_path)
    obs_all = torch.tensor(z['obs'], dtype=torch.float32, device=device)
    act_all = torch.tensor(z['actions'], dtype=torch.float32, device=device)
    ep_ids = z['episode']

    H = 15  # imagination horizon
    n_trials = 50
    errors = np.zeros((n_trials, H))  # MSE per step
    vel_errors = np.zeros((n_trials, H))

    rng = np.random.default_rng(42)
    unique_eps = np.unique(ep_ids)
    trial = 0
    while trial < n_trials:
        ep = rng.choice(unique_eps)
        idx = np.where(ep_ids == ep)[0]
        if len(idx) < H + 60:
            continue
        t0 = rng.integers(50, len(idx) - H - 2)

        # seed: posterior-filter up to t0
        se_d, sd = dyn.initial(1, device)
        ee_d, senv = envm.initial(1, device)
        obs_seq = obs_all[idx]
        act_seq = act_all[idx]
        scan_in = torch.cat([obs_seq[:, vel_size:vel_size + scan_size],
                             obs_seq[:, -1:]], -1)
        with torch.no_grad():
            prev_a = torch.zeros(1, 2, device=device)
            for t in range(t0):
                nd, (qm, qs) = dyn(sd, prev_a, obs_seq[t:t+1, :vel_size], se_d)
                sd = dyn.sample(qm, qs)
                se_d = nd
                ed, (em, es) = envm(senv, obs_seq[t:t+1, :vel_size],
                                    scan_in[t:t+1], ee_d)
                senv = envm.sample(em, es)
                ee_d = ed
                prev_a = act_seq[t:t+1]

            # imagine forward H steps, compare with actual
            for h in range(H):
                a = act_seq[t0 + h:t0 + h + 1]
                nd, (pm, ps) = dyn.prior(sd, a, se_d)
                sd = pm + ps * torch.randn_like(ps)
                se_d = nd
                x_hat = dyn_dec(sd)  # predicted velocity
                ed, (em, es) = envm.prior(senv, x_hat, ee_d)
                senv = em + es * torch.randn_like(es)
                ee_d = ed
                scan_hat = env_dec(senv)  # predicted scan

                # ground truth
                scan_true = scan_in[t0 + h + 1]
                vel_true = obs_seq[t0 + h + 1, :vel_size]
                errors[trial, h] = float(torch.mean((scan_hat[0] - scan_true) ** 2))
                vel_errors[trial, h] = float(torch.mean((x_hat[0] - vel_true) ** 2))

        trial += 1

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    steps = np.arange(1, H + 1)

    for ax, errs, title, ylabel in [
        (axes[0], errors, 'Scan Prediction', 'Scan MSE'),
        (axes[1], vel_errors, 'Velocity Prediction', 'Velocity MSE')]:
        mean = errs.mean(axis=0)
        p25 = np.percentile(errs, 25, axis=0)
        p75 = np.percentile(errs, 75, axis=0)
        ax.fill_between(steps, p25, p75, alpha=0.3, color='#22D3EE')
        ax.plot(steps, mean, color='#22D3EE', lw=2.5, marker='o', ms=4)
        ax.set_xlabel('Horizon step', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f'{title} — 15-step Imagination Accuracy', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.2)
        ax.set_xlim(0.5, H + 0.5)

    fig.suptitle('Dual-RSSM World Model Prediction Accuracy (n=50 seed states)',
                 fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig('/root/wm_prediction_accuracy.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f'saved /root/wm_prediction_accuracy.png')
    print(f'Scan MSE: step1={errors[:,0].mean():.4f}, step5={errors[:,4].mean():.4f}, '
          f'step10={errors[:,9].mean():.4f}, step15={errors[:,14].mean():.4f}')
    print(f'Vel  MSE: step1={vel_errors[:,0].mean():.4f}, step5={vel_errors[:,4].mean():.4f}, '
          f'step10={vel_errors[:,9].mean():.4f}, step15={vel_errors[:,14].mean():.4f}')


if __name__ == '__main__':
    main()
