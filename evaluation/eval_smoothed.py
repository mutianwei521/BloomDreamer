#!/usr/bin/env python3
"""eval_smoothed.py — Evaluate gen17d with action smoothing to reduce jitter.
Smoothing: a_t = alpha * actor(s_t) + (1-alpha) * a_{t-1}
This is a test-time trick, no retraining needed."""
import argparse
import math
import numpy as np
import torch

import rclpy
from bloom_env.env import BloomFrontEnv
from train_dual_rssm import RSSM, mlp
from imagine import load_frozen
from dreamer_online import StochasticActor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt',
                    default='/mnt/d/USV具身20261013/bloom_env_out/server/gen17d.pt')
    ap.add_argument('--world-ckpt',
                    default='/root/dual_rssm_data/server/patches_wm12.pt')
    ap.add_argument('--episodes', type=int, default=10)
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--alpha', type=float, default=0.7,
                    help='smoothing: a_t = alpha*new + (1-alpha)*prev')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='/root/dual_rssm_data/stat_smoothed.npz')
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

    rclpy.init()
    env = BloomFrontEnv(control_hz=12.0, max_steps=args.steps,
                        world='madine_train',
                        total_curriculum_steps=10_000_000,
                        front_finder='generic', d_mode='nearest',
                        w_pen=0.5, obs_heading=True,
                        circ_bonus=2.0, u_floor=0.5, d_scale=2.5)

    all_rets, all_laps, all_encs = [], [], []
    from scipy.spatial import ConvexHull
    from matplotlib.path import Path as MplPath

    for ep in range(args.episodes):
        obs = env.reset()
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

        prev_a = np.zeros(2)
        x_list, y_list = [], []
        ret, t, done = 0.0, 0, False

        while not done and t < args.steps:
            px, py, _ = env.pose if env.pose else (0, 0, 0)
            x_list.append(px); y_list.append(py)
            with torch.no_grad():
                a_raw = actor.sample(torch.cat([senv, sd], -1),
                                     deterministic=True)[0].cpu().numpy()
            # action smoothing
            a = args.alpha * a_raw + (1 - args.alpha) * prev_a
            prev_a = a.copy()
            obs, r, done, trunc, info = env.step(a)
            ret += r; t += 1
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

        x = np.array(x_list); y = np.array(y_list)
        ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
        laps = abs(np.diff(ang).sum() / (2 * np.pi))
        all_rets.append(ret / max(t, 1))
        all_laps.append(laps)

        # containment
        try:
            from bloom_interfaces.srv import BloomQuery
            qnode = rclpy.create_node('contain')
            cli = qnode.create_client(BloomQuery, '/bloom/query')
            cli.wait_for_service(timeout_sec=3.0)
            # get field
            xs = np.linspace(-300, 300, 100)
            ys = np.linspace(-170, 170, 60)
            C = np.zeros((len(ys), len(xs)))
            for i, yy in enumerate(ys):
                for j, xx in enumerate(xs):
                    rq = BloomQuery.Request()
                    rq.x, rq.y = float(xx), float(yy)
                    fu = cli.call_async(rq)
                    rclpy.spin_until_future_complete(qnode, fu, timeout_sec=1.0)
                    C[i, j] = fu.result().concentration if fu.done() else 0
            qnode.destroy_node()
            pts = np.stack([x, y], 1)
            hull = ConvexHull(pts)
            poly = MplPath(pts[hull.vertices])
            X, Y = np.meshgrid(xs, ys)
            near = (np.hypot(X - x.mean(), Y - y.mean()) < 90) & (C >= 0.5)
            if near.sum() > 5:
                enc = poly.contains_points(
                    np.stack([X[near], Y[near]], 1)).mean()
            else:
                enc = float('nan')
        except Exception:
            enc = float('nan')
        all_encs.append(enc)
        print(f'[smooth ep {ep}]: ret {ret/max(t,1):+.1f} laps {laps:.1f} '
              f'enc {enc:.0%}', flush=True)

    env.close(); env.destroy_node(); rclpy.try_shutdown()
    mean_e = np.nanmean(all_encs) if all_encs else 0
    std_e = np.nanstd(all_encs) if all_encs else 0
    succ = sum(1 for e in all_encs if e >= 0.5)
    print(f'\nSMOOTHED (alpha={args.alpha}):')
    print(f'  Mean ret: {np.mean(all_rets):+.1f} +/- {np.std(all_rets):.1f}')
    print(f'  Mean laps: {np.mean(all_laps):.1f} +/- {np.std(all_laps):.1f}')
    print(f'  Mean enc: {mean_e:.0%} +/- {std_e:.0%}')
    print(f'  Success: {succ}/{len(all_encs)}')
    np.savez(args.out, returns=all_rets, laps=all_laps,
             containments=all_encs)
    print('SMOOTH_EVAL_DONE', flush=True)


if __name__ == '__main__':
    main()
