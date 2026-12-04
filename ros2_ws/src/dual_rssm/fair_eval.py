#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fair_eval.py — evaluate the v3 actor at EASY spawns (mu~0) so the
comparison against v2's easy-spawn numbers is apples-to-apples."""
import argparse

import numpy as np
import torch

import rclpy

from bloom_env.env import BloomFrontEnv
from train_dual_rssm import RSSM, mlp
from imagine import load_frozen
from dreamer_online import StochasticActor, RewardEnsemble


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/root/dual_rssm_data/dreamer_online_v2.pt')
    ap.add_argument('--world-ckpt', default='/root/dual_rssm_data/dual_rssm.pt')
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.world_ckpt, map_location=device, weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size']
    dyn, dyn_dec, envm, _, _ = load_frozen(args.world_ckpt, device)
    actor = StochasticActor(envm.stoch + dyn.stoch, ck['act_size']).to(device)
    v3 = torch.load(args.ckpt, map_location=device, weights_only=False)
    actor.load_state_dict(v3['actor'])
    actor.eval()

    rclpy.init()
    env = BloomFrontEnv(control_hz=12.0, max_steps=args.steps,
                        world='madine_train',
                        total_curriculum_steps=10_000_000)   # mu ~ 0
    for ep in range(args.episodes):
        obs = env.reset()
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        vel_t = obs_t[:, :vel_size]
        scan_t = torch.cat([obs_t[:, vel_size:vel_size + scan_size],
                            obs_t[:, -1:]], -1)
        se_d, sd = dyn.initial(1, device)
        ee_d, senv = envm.initial(1, device)
        with torch.no_grad():
            se_d, (qm, qs) = dyn(sd, torch.zeros(1, 2, device=device), vel_t, se_d)
            sd = dyn.sample(qm, qs)
            ee_d, (em, es) = envm(senv, vel_t, scan_t, ee_d)
            senv = envm.sample(em, es)
        ret, t, done = 0.0, 0, False
        while not done and t < args.steps:
            with torch.no_grad():
                a = actor.sample(torch.cat([senv, sd], -1),
                                 deterministic=True)[0].cpu().numpy()
            obs, r, done, trunc, info = env.step(a)
            ret += r
            t += 1
            obs_t = torch.tensor(obs, dtype=torch.float32,
                                 device=device).unsqueeze(0)
            vel_t = obs_t[:, :vel_size]
            scan_t = torch.cat([obs_t[:, vel_size:vel_size + scan_size],
                                obs_t[:, -1:]], -1)
            a_t = torch.tensor(a, dtype=torch.float32,
                               device=device).unsqueeze(0)
            with torch.no_grad():
                se_d, (qm, qs) = dyn(sd, a_t, vel_t, se_d)
                sd = dyn.sample(qm, qs)
                ee_d, (em, es) = envm(senv, vel_t, scan_t, ee_d)
                senv = envm.sample(em, es)
            done = done or trunc
        print(f'[FAIR EVAL mu~0] ep {ep}: return {ret:.1f} over {t} steps '
              f'({ret / max(t, 1):+.2f}/step)', flush=True)
    env.close()
    env.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
