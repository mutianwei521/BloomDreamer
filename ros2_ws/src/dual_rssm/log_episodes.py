#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""log_episodes.py — run the BC actor for a few episodes, logging boat pose,
signed front distance and the bloom field snapshot for later animation."""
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
    ap.add_argument('--ckpt', default='/root/dual_rssm_data/server/gen4a_bcinit.pt')
    ap.add_argument('--world-ckpt', default='/root/dual_rssm_data/dual_rssm.pt')
    ap.add_argument('--episodes', type=int, default=6)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--front-finder', type=str, default='belt')
    ap.add_argument('--d-mode', type=str, default='forward')
    ap.add_argument('--w-pen', type=float, default=0.0)
    ap.add_argument('--d-scale', type=float, default=4.0)
    ap.add_argument('--patrol-mode', action='store_true')
    ap.add_argument('--obs-heading', action='store_true')
    ap.add_argument('--circ-bonus', type=float, default=0.0)
    ap.add_argument('--u-floor', type=float, default=0.0)
    ap.add_argument('--snap-x', type=float, default=260.0)
    ap.add_argument('--snap-y', type=float, default=45.0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='/root/dual_rssm_data/anim_log.npz')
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

    # boat pose listener (bridge topic, first entry = model world pose)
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

    from bloom_interfaces.srv import BloomQuery
    qnode = rclpy.create_node('field_snap')
    cli = qnode.create_client(BloomQuery, '/bloom/query')
    have_srv = cli.wait_for_service(timeout_sec=5.0)

    def snapshot():
        """coarse concentration grid around the front belt (y~0)"""
        xs = np.linspace(-args.snap_x, args.snap_x, 104)
        ys = np.linspace(-args.snap_y, args.snap_y, 48)
        C = np.full((len(ys), len(xs)), np.nan, dtype=np.float32)
        for i, y in enumerate(ys):
            row = []
            for j, x in enumerate(xs):
                rq = BloomQuery.Request()
                rq.x, rq.y = float(x), float(y)
                fu = cli.call_async(rq)
                rclpy.spin_until_future_complete(qnode, fu, timeout_sec=1.0)
                row.append(fu.result().concentration if fu.done() else np.nan)
            C[i] = row
        return C, xs, ys

    eps = {}
    fields = {}
    for ep in range(args.episodes):
        obs = env.reset()
        if have_srv:
            C, xs, ys = snapshot()
            fields[f'f{ep}'] = C
            print(f'[anim] ep {ep}: field snapshot done', flush=True)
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
        rec = []
        ret, t, done = 0.0, 0, False
        while not done and t < args.steps:
            px, py, pyaw = env.pose if env.pose is not None else (0, 0, 0)
            with torch.no_grad():
                a = actor.sample(torch.cat([senv, sd], -1),
                                 deterministic=True)[0].cpu().numpy()
            rec.append((px, py, pyaw, float(obs[-1]), ret))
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
        rec.append((px, py, pyaw, float(obs[-1]), ret))
        arr = np.asarray(rec, dtype=np.float32)
        eps[f'ep{ep}'] = arr
        ps = ret / max(t, 1)
        print(f'[anim] ep {ep}: {t} steps return {ret:.1f} ({ps:+.2f}/step) '
              f'final d={arr[-1, 3]:+.2f}', flush=True)

    env.close()
    env.destroy_node()

    out = dict(eps)
    out.update(fields)
    if have_srv:
        out['fx'], out['fy'] = xs, ys
    np.savez(args.out, **out)
    print(f'saved {args.out} ({len(eps)} eps, {len(fields)} snapshots)',
          flush=True)
    rclpy.try_shutdown()
    print('LOG_DONE', flush=True)


if __name__ == '__main__':
    main()
