#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_actor.py — step 7: deploy the dreamed Actor in the real environment.

Runs BloomFrontEnv while filtering the frozen Dual-RSSM posteriors online
with real observations; the Actor acts on the latent states. Reports episode
returns vs. the heuristic baseline.

usage: ros2 run ... python3 eval_actor.py --ckpt /root/dual_rssm_data \
        --episodes 2 --steps 120 --world madine_train
"""
import argparse
import time

import numpy as np
import torch

import rclpy

from bloom_env.env import BloomFrontEnv
from bloom_env.random_demo import heuristic_action

from train_dual_rssm import RSSM, mlp
from imagine import Actor, load_frozen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-dir', default='/root/dual_rssm_data')
    ap.add_argument('--episodes', type=int, default=2)
    ap.add_argument('--steps', type=int, default=120)
    ap.add_argument('--hz', type=float, default=12.0)
    ap.add_argument('--world', type=str, default='madine_train')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(f'{args.ckpt_dir}/dual_rssm.pt', map_location=device,
                    weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size'] - 1 + 1 - 1
    scan_size = ck['scan_size']
    dyn, dyn_dec, env, env_dec, rew = load_frozen(
        f'{args.ckpt_dir}/dual_rssm.pt', device)
    actor = Actor(dyn.stoch + env.stoch, ck['act_size']).to(device)
    actor.load_state_dict(
        torch.load(f'{args.ckpt_dir}/actor_imagination.pt',
                   map_location=device, weights_only=False)['actor'])
    actor.eval()

    rclpy.init()
    env_ros = BloomFrontEnv(control_hz=args.hz, max_steps=args.steps,
                            world=args.world)

    rng = np.random.default_rng(0)
    for ep in range(args.episodes):
        obs = env_ros.reset()
        # initialize latents from the first observation (posterior step)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        vel_t = obs_t[:, :vel_size]
        scan_t = torch.cat([obs_t[:, vel_size:vel_size + scan_size],
                            obs_t[:, -1:]], -1)
        se_d, se_s = dyn.initial(1, device)
        ee_d, ee_s = env.initial(1, device)
        sd, senv = se_s, ee_s
        with torch.no_grad():
            se_d, (qm, qs) = dyn(sd, torch.zeros(1, ck['act_size'],
                                                 device=device), vel_t, se_d)
            sd = dyn.sample(qm, qs)
            ee_d, (em, es) = env(senv, vel_t, scan_t, ee_d)
            senv = env.sample(em, es)

        ret_actor, steps = 0.0, 0
        done = False
        t0 = time.time()
        while not done and steps < args.steps:
            with torch.no_grad():
                a = actor(torch.cat([senv, sd], -1))[0].cpu().numpy()
            obs, r, done, trunc, info = env_ros.step(a)
            ret_actor += r
            steps += 1
            # online posterior filter update with the real observation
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
                ee_d, (em, es) = env(senv, vel_t, scan_t, ee_d)
                senv = env.sample(em, es)
            done = done or trunc
        env_ros.get_logger().info(
            f'EVAL ep {ep}: actor return {ret_actor:.1f} over {steps} steps '
            f'({time.time() - t0:.0f}s wall)')
    env_ros.close()
    env_ros.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
