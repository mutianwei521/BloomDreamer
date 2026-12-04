#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fair_eval_all.py — closed-loop eval of ALL server arms in ONE sim session.

Same protocol as fair_eval.py (mu~0 spawns, deterministic actor, world model
from the frozen dual_rssm.pt, 3 episodes x 200 steps) so numbers are directly
comparable with the v2 reference evaluated in the same session.
"""
import argparse
import glob
import os

import numpy as np
import torch

import rclpy

from bloom_env.env import BloomFrontEnv
from train_dual_rssm import RSSM, mlp
from imagine import load_frozen
from dreamer_online import StochasticActor


def run_episodes(env, actor, dyn, envm, device, vel_size, scan_size,
                 n_eps, steps):
    rets, lens = [], []
    for ep in range(n_eps):
        obs = env.reset()
        # env-model input = scan beams + signed-d column. With heading in the
        # obs the layout is [scan | u,v,w | d | sin | cos], so the d column is
        # at -3, not -1 (heading channels must NOT reach the env model)
        # NOTE: train_dual_rssm built env inputs as obs[vel:vel+scan]+obs[-1:]
        # even in the heading era (547-dim), slicing [scan541-543 + sin/cos]
        # + cos as the 'd' column — dirty but SELF-CONSISTENT with what the
        # envm was trained on. Replicate exactly.
        d_col = -1
        obs_t = torch.tensor(obs, dtype=torch.float32,
                             device=device).unsqueeze(0)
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
        while not done and t < steps:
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
        rets.append(ret)
        lens.append(t)
        print(f'    ep {ep}: return {ret:.1f} over {t} steps '
              f'({ret / max(t, 1):+.2f}/step)', flush=True)
    return rets, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--world-ckpt', default='/root/dual_rssm_data/dual_rssm.pt')
    ap.add_argument('--v2', default='/root/dual_rssm_data/dreamer_online_v2.pt')
    ap.add_argument('--arms-dir', default='/root/dual_rssm_data/server')
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--front-finder', type=str, default='belt')
    ap.add_argument('--d-mode', type=str, default='forward')
    ap.add_argument('--w-pen', type=float, default=0.0)
    ap.add_argument('--obs-heading', action='store_true')
    ap.add_argument('--circ-bonus', type=float, default=0.0)
    ap.add_argument('--u-floor', type=float, default=0.0)
    ap.add_argument('--use-ckpt-envm', action='store_true',
                    help='evaluate each actor under its OWN fine-tuned env '
                         'RSSM from the checkpoint (faithful to its '
                         'training-time latents)')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.world_ckpt, map_location=device, weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size']
    dyn, dyn_dec, envm, _, _ = load_frozen(args.world_ckpt, device)
    lat = envm.stoch + dyn.stoch

    # arm list: v2 reference first, then every *.pt in arms-dir
    arms = [('v2_ref', args.v2)]
    for p in sorted(glob.glob(os.path.join(args.arms_dir, '*.pt'))):
        arms.append((os.path.splitext(os.path.basename(p))[0], p))

    rclpy.init()
    env = BloomFrontEnv(control_hz=12.0, max_steps=args.steps,
                        world='madine_train',
                        total_curriculum_steps=10_000_000,
                        front_finder=args.front_finder,
                        d_mode=args.d_mode,
                        w_pen=args.w_pen,
                        obs_heading=args.obs_heading,
                        circ_bonus=args.circ_bonus,
                        u_floor=args.u_floor)   # mu ~ 0
    results = {}
    base_envm_state = {k: v.clone() for k, v in envm.state_dict().items()}
    for name, path in arms:
        actor = StochasticActor(lat, ck['act_size']).to(device)
        w = torch.load(path, map_location=device, weights_only=False)
        actor.load_state_dict(w['actor'])
        actor.eval()
        try:
            if args.use_ckpt_envm and 'envm' in w:
                envm.load_state_dict(w['envm'])
            else:
                envm.load_state_dict(base_envm_state)
        except RuntimeError as exc:
            # arm was trained under a different obs layout — fall back to
            # the base world model and say so (cross-era arms are then
            # qualitative only)
            print(f'  [warn] {name}: envm mismatch, using base envm',
                  flush=True)
            envm.load_state_dict(base_envm_state)
        print(f'== arm {name} ==', flush=True)
        rets, lens = run_episodes(env, actor, dyn, envm, device,
                                  vel_size, scan_size, args.episodes,
                                  args.steps)
        ps = [r / max(l, 1) for r, l in zip(rets, lens)]
        results[name] = (float(np.mean(ps)), float(np.max(ps)),
                         float(np.min(ps)))
        print(f'  -> {name}: mean {results[name][0]:+.2f}/step '
              f'best {results[name][1]:+.2f} worst {results[name][2]:+.2f}',
              flush=True)
        del actor
        torch.cuda.empty_cache()

    print('\n===== FAIR_EVAL_ALL LEADERBOARD (per-step, mu~0) =====',
          flush=True)
    for name, (m, b, w) in sorted(results.items(), key=lambda x: -x[1][0]):
        print(f'{name:14s} mean {m:+7.2f}  best {b:+7.2f}  worst {w:+7.2f}',
              flush=True)
    env.close()
    env.destroy_node()
    rclpy.try_shutdown()
    print('FAIR_EVAL_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
