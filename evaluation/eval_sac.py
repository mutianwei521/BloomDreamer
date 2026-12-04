#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_sac.py — Evaluate the SAC baseline (model-free, no world model).
SAC actor takes raw 547-dim observation directly → action (no latent filtering)."""
import argparse
import numpy as np
import torch
import torch.nn as nn

import rclpy
from bloom_env.env import BloomFrontEnv
from sac_baseline import SACActor

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt',
                    default='/mnt/d/USV具身20261013/bloom_env_out/server/sac_actor.pt')
    ap.add_argument('--episodes', type=int, default=10)
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='/root/dual_rssm_data/stat_sac.npz')
    args = ap.parse_args()

    device = torch.device(args.device)
    # load SAC actor (takes raw obs, not latent)
    w = torch.load(args.ckpt, map_location=device, weights_only=False)
    obs_dim = 547
    actor = SACActor(obs_dim, 2).to(device)
    actor.load_state_dict(w['actor'])
    actor.eval()

    rclpy.init()
    env = BloomFrontEnv(control_hz=12.0, max_steps=args.steps,
                        world='madine_train',
                        total_curriculum_steps=10_000_000,
                        front_finder='generic',
                        d_mode='nearest',
                        w_pen=0.5, obs_heading=True,
                        circ_bonus=2.0, u_floor=0.5, d_scale=2.5)

    all_rets, all_paths, all_laps = [], [], []
    for ep in range(args.episodes):
        obs = env.reset()
        obs_t = torch.tensor(obs, dtype=torch.float32,
                             device=device).unsqueeze(0)
        ret, t, done = 0.0, 0, False
        x_list, y_list = [], []
        while not done and t < args.steps:
            px, py, _ = env.pose if env.pose else (0, 0, 0)
            x_list.append(px); y_list.append(py)
            with torch.no_grad():
                a = actor.sample(obs_t, deterministic=True)[0].flatten().cpu().numpy()
            obs, r, done, trunc, info = env.step(a)
            ret += r
            t += 1
            obs_t = torch.tensor(obs, dtype=torch.float32,
                                 device=device).unsqueeze(0)
            done = done or trunc
        x = np.array(x_list); y = np.array(y_list)
        path = np.hypot(np.diff(x), np.diff(y)).sum()
        ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
        laps = abs(np.diff(ang).sum() / (2 * np.pi))
        all_rets.append(ret / max(t, 1))
        all_paths.append(path)
        all_laps.append(laps)
        print(f'SAC ep {ep}: {t} steps, path {path:.0f}m, laps {laps:.1f}, '
              f'ret {ret/max(t,1):+.1f}/step', flush=True)

    env.close(); env.destroy_node(); rclpy.try_shutdown()
    print(f'\nSAC SUMMARY: laps {np.mean(all_laps):.1f}±{np.std(all_laps):.1f} | '
          f'ret {np.mean(all_rets):.1f}±{np.std(all_rets):.1f} | '
          f'path {np.mean(all_paths):.0f}±{np.std(all_paths):.0f}m')
    np.savez(args.out, returns=all_rets, paths=all_paths, laps=all_laps)
    print('SAC_EVAL_DONE', flush=True)


if __name__ == '__main__':
    main()
