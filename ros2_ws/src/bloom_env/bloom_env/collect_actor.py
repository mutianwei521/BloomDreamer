#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""collect_actor.py — collect episodes with a trained actor (policy-matched
data for the server-side big-budget dreamer run).

The v2 recipe worked because late dream iterations seeded imagination from
the CURRENT policy's own episodes. The server has no sim, so we collect
actor-driven episodes locally (same npz schema as collect_dataset.py) and
rsync them up as dataset4.npz.

usage (inside bloom_ws, sim stack running):
  ros2 run bloom_env collect_actor --ckpt /root/dual_rssm_data/dreamer_online_v2.pt \
      --world-ckpt /root/dual_rssm_data/dual_rssm.pt \
      --episodes 40 --steps 200 --out /root/dual_rssm_data/dataset4.npz
"""
import argparse

import numpy as np
import torch

import rclpy

from bloom_env.env import BloomFrontEnv
from train_dual_rssm import RSSM, mlp
from imagine import load_frozen
from dreamer_online import StochasticActor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/root/dual_rssm_data/dreamer_online_v2.pt')
    ap.add_argument('--world-ckpt', default='/root/dual_rssm_data/dual_rssm.pt')
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--hz', type=float, default=12.0)
    ap.add_argument('--front-finder', type=str, default='belt')
    ap.add_argument('--d-mode', type=str, default='forward')
    ap.add_argument('--w-pen', type=float, default=0.0)
    ap.add_argument('--obs-heading', action='store_true')
    ap.add_argument('--d-scale', type=float, default=4.0)
    ap.add_argument('--circ-bonus', type=float, default=0.0)
    ap.add_argument('--u-floor', type=float, default=0.0)
    ap.add_argument('--noise', type=float, default=0.15,
                    help='action noise for exploration (0 = greedy)')
    ap.add_argument('--world', default='madine_train')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='/root/dual_rssm_data/dataset4.npz')
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.world_ckpt, map_location=device, weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size']
    dyn, dyn_dec, envm, env_dec, _ = load_frozen(args.world_ckpt, device)
    actor = StochasticActor(envm.stoch + dyn.stoch, ck['act_size']).to(device)
    v2 = torch.load(args.ckpt, map_location=device, weights_only=False)
    actor.load_state_dict(v2['actor'])
    if 'envm' in v2:                     # use the fine-tuned env RSSM
        envm.load_state_dict(v2['envm'])
    actor.eval()
    rng = np.random.default_rng(7)

    rclpy.init()
    env = BloomFrontEnv(control_hz=args.hz, max_steps=args.steps,
                        world=args.world,
                        total_curriculum_steps=10_000_000,
                        front_finder=args.front_finder,
                        d_mode=args.d_mode,
                        w_pen=args.w_pen,
                        obs_heading=args.obs_heading,
                        circ_bonus=args.circ_bonus,
                        u_floor=args.u_floor)   # mu ~ 0 spawns
    O, A, V, R, E = [], [], [], [], []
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
        ep_obs, ep_act, ep_vel, ep_rew = [obs], [], [], []
        ret, done, t = 0.0, False, 0
        while not done and t < args.steps:
            with torch.no_grad():
                a = actor.sample(torch.cat([senv, sd], -1))[0].cpu().numpy()
            a = np.clip(a + rng.normal(0, args.noise, 2), -1, 1)
            obs, r, done, trunc, info = env.step(a)
            ret += r
            t += 1
            ep_obs.append(obs)
            ep_act.append(a)
            ep_rew.append(r)
            ep_vel.append(list(env._vel))
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            vel_t = obs_t[:, :vel_size]
            scan_t = torch.cat([obs_t[:, vel_size:vel_size + scan_size],
                                obs_t[:, -1:]], -1)
            a_t = torch.tensor(a, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                se_d, (qm, qs) = dyn(sd, a_t, vel_t, se_d)
                sd = dyn.sample(qm, qs)
                ee_d, (em, es) = envm(senv, vel_t, scan_t, ee_d)
                senv = envm.sample(em, es)
            done = done or trunc
        O.append(np.asarray(ep_obs, dtype=np.float32))
        A.append(np.asarray(ep_act, dtype=np.float32))
        V.append(np.asarray(ep_vel, dtype=np.float32))
        R.append(np.asarray(ep_rew, dtype=np.float32))
        E.append(np.full(len(ep_act), ep, dtype=np.int64))
        env.get_logger().info(f'[actor-collect] ep {ep}: {t} steps '
                              f'return {ret:.1f} ({ret / max(t, 1):+.2f}/step)')
    env.close()
    env.destroy_node()
    rclpy.try_shutdown()
    np.savez(args.out,
             obs=np.concatenate(O), actions=np.concatenate(A),
             vel=np.concatenate(V), rewards=np.concatenate(R),
             episode=np.concatenate(E))
    print(f'saved {args.out} ({args.episodes} episodes)', flush=True)


if __name__ == '__main__':
    main()
