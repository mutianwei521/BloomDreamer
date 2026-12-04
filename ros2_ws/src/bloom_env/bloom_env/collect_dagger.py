#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""collect_dagger.py — DAgger data: BC actor rolls out, expert labels EVERY
state it visits (including lost/recovery states that good episodes never
contain). Fixes the two diagnosed BC failure causes: scarce recovery demos
and heterogeneous homing-vs-circling behavior.

Saves a state-level table (lat, act_label) plus the raw rollout for optional
world-model retraining.
"""
import argparse
import math

import numpy as np
import torch

import rclpy

from bloom_env.env import BloomFrontEnv
from bloom_env.collect_dataset import expert_action
from train_dual_rssm import RSSM, mlp
from imagine import load_frozen
from dreamer_online import StochasticActor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/root/dual_rssm_data/server/patches_bc.pt')
    ap.add_argument('--world-ckpt',
                    default='/root/dual_rssm_data/server/patches_wm.pt')
    ap.add_argument('--episodes', type=int, default=10)
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--front-finder', type=str, default='generic')
    ap.add_argument('--d-mode', type=str, default='nearest')
    ap.add_argument('--noise', type=float, default=0.05)
    ap.add_argument('--label-min-d', type=float, default=25.0,
                    help='skip labels when |d|>this many meters — the '
                         'expert is unreliable deep in flat water')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='/root/dual_rssm_data/daggerP.npz')
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.world_ckpt, map_location=device, weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size']
    dyn, dyn_dec, envm, env_dec, _ = load_frozen(args.world_ckpt, device)
    actor = StochasticActor(envm.stoch + dyn.stoch, ck['act_size']).to(device)
    w = torch.load(args.ckpt, map_location=device, weights_only=False)
    actor.load_state_dict(w['actor'])
    if 'envm' in w:
        envm.load_state_dict(w['envm'])
    actor.eval()
    rng = np.random.default_rng(3)

    rclpy.init()
    env = BloomFrontEnv(control_hz=12.0, max_steps=args.steps,
                        world='madine_train',
                        total_curriculum_steps=10_000_000,
                        front_finder=args.front_finder,
                        d_mode=args.d_mode)

    LAT, ACT, DABS, EP = [], [], [], []
    for ep in range(args.episodes):
        obs = env.reset()
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        vel_t = obs_t[:, :vel_size]
        scan_t = torch.cat([obs_t[:, vel_size:vel_size + scan_size],
                            obs_t[:, -1:]], -1)
        se_d, sd = dyn.initial(1, device)
        ee_d, senv = envm.initial(1, device)
        with torch.no_grad():
            se_d, (qm, qs) = dyn(sd, torch.zeros(1, 2, device=device),
                                 vel_t, se_d)
            sd = dyn.sample(qm, qs)
            ee_d, (em, es) = envm(senv, vel_t, scan_t, ee_d)
            senv = envm.sample(em, es)
        ret, t, done = 0.0, 0, False
        n_lab = 0
        while not done and t < args.steps:
            lat = torch.cat([senv, sd], -1)
            a_expert = expert_action(env)               # label BEFORE acting
            d_obs = float(obs[-1])                      # normalized |d|<=1
            if abs(d_obs) * 20.0 <= args.label_min_d and \
                    a_expert is not None:
                LAT.append(lat[0].cpu().numpy())
                ACT.append(np.clip(a_expert, -1.0, 1.0))
                DABS.append(abs(d_obs) * 20.0)
                EP.append(ep)
                n_lab += 1
            with torch.no_grad():
                a = actor.sample(lat, deterministic=True)[0].cpu().numpy()
            a = np.clip(a + rng.normal(0, args.noise, 2), -1.0, 1.0)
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
        print(f'[dagger] ep {ep}: {t} steps return {ret:.1f} '
              f'({ret / max(t, 1):+.2f}/step) labels {n_lab}', flush=True)

    env.close()
    env.destroy_node()
    rclpy.try_shutdown()
    np.savez(args.out,
             lat=np.asarray(LAT, dtype=np.float32),
             act_label=np.asarray(ACT, dtype=np.float32),
             d_abs=np.asarray(DABS, dtype=np.float32),
             episode=np.asarray(EP, dtype=np.int64))
    print(f'saved {args.out}: {len(LAT)} labels '
          f'(mean |d| {np.mean(DABS):.1f} m)', flush=True)
    print('DAGGER_COLLECT_DONE', flush=True)


if __name__ == '__main__':
    main()
