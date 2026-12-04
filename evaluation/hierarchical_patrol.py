#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hierarchical_patrol.py — Hierarchical multi-patch patrol controller.
LOWER layer: trained actor handles bloom-edge circling.
UPPER layer: state machine switches patches after lap completion."""
import argparse
import math

import numpy as np
import torch

import rclpy
from bloom_env.env import BloomFrontEnv
from train_dual_rssm import RSSM, mlp
from imagine import load_frozen
from dreamer_online import StochasticActor

CIRCLE = 0
TRANSIT = 1


def _find_next(env, x, y):
    best, best_d = None, 1e9
    for r in (50.0, 100.0, 150.0, 200.0):
        for k in range(24):
            a = 2 * math.pi * k / 24
            px, py = x + r * math.cos(a), y + r * math.sin(a)
            q = env.query(px, py)
            if q and q.in_water and q.concentration >= env.threshold:
                is_vis = any(math.hypot(px-vp[0], py-vp[1]) < 20.0
                             for vp in env._visited_patches)
                if not is_vis:
                    d = math.hypot(px-x, py-y)
                    if d < best_d:
                        best_d, best = d, (px, py)
        if best is not None:
            break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt',
                    default='/root/dual_rssm_data/server/gen17d.pt')
    ap.add_argument('--world-ckpt',
                    default='/root/dual_rssm_data/server/patches_wm12.pt')
    ap.add_argument('--episodes', type=int, default=4)
    ap.add_argument('--steps', type=int, default=3600)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out',
                    default='/root/dual_rssm_data/hier_patrol.npz')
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
                        front_finder='generic',
                        d_mode='nearest',
                        w_pen=0.5, obs_heading=True,
                        circ_bonus=2.0, u_floor=0.5, d_scale=2.5)

    def get_action(senv_, sd_, mode, x_, y_, yaw_, target_):
        if mode == TRANSIT and target_ is not None:
            dx, dy = target_[0]-x_, target_[1]-y_
            if math.hypot(dx, dy) < 8.0:
                return None
            desired = math.atan2(dy, dx)
            ye = (desired - yaw_ + math.pi) % (2*math.pi) - math.pi
            steer = float(np.clip(1.5*ye, -1.0, 1.0))
            return np.array([0.8 - 0.5*steer, 0.8 + 0.5*steer])
        with torch.no_grad():
            return actor.sample(torch.cat([senv_, sd_], -1),
                               deterministic=True)[0].detach().cpu().numpy()

    all_eps = {}
    for ep in range(args.episodes):
        obs = env.reset()
        obs_t = torch.tensor(obs, dtype=torch.float32,
                             device=device).unsqueeze(0)
        vel_t = obs_t[:, :vel_size]
        scan_t = torch.cat([obs_t[:, vel_size:vel_size+scan_size],
                            obs_t[:, -1:]], -1)
        se_d, sd = dyn.initial(1, device)
        ee_d, senv = envm.initial(1, device)
        with torch.no_grad():
            se_d, (qm, qs) = dyn(sd, torch.zeros(1, 2, device=device),
                                 vel_t, se_d)
            sd = dyn.sample(qm, qs)
            ee_d, (em, es) = envm(senv, vel_t, scan_t, ee_d)
            senv = envm.sample(em, es)

        state = CIRCLE
        patches_done = 0
        transit_target = None
        rec = []
        ret, t, done = 0.0, 0, False

        while not done and t < args.steps:
            x, y, yaw = env.pose
            a = get_action(senv, sd, state, x, y, yaw, transit_target)

            if a is None:
                state = CIRCLE
                env._circ_angle = 0.0
                transit_target = None
                env.get_logger().info(
                    f'[patrol] ep{ep}: arrived at patch #{patches_done+1}')
                with torch.no_grad():
                    a = actor.sample(torch.cat([senv, sd], -1),
                                   deterministic=True)[0].detach().cpu().numpy()

            obs, r, done, trunc, info = env.step(a)
            ret += r
            t += 1
            rec.append((x, y, yaw, float(obs[-1]), ret, state, patches_done))

            if info.get('lap', False) and state == CIRCLE:
                patches_done += 1
                state = TRANSIT
                transit_target = _find_next(env, x, y)
                env.get_logger().info(
                    f'[patrol] ep{ep}: LAP {patches_done} done! '
                    f'transit → {transit_target}')

            obs_t = torch.tensor(obs, dtype=torch.float32,
                                 device=device).unsqueeze(0)
            vel_t = obs_t[:, :vel_size]
            scan_t = torch.cat([obs_t[:, vel_size:vel_size+scan_size],
                                obs_t[:, -1:]], -1)
            a_t = torch.tensor(a, dtype=torch.float32,
                               device=device).unsqueeze(0)
            with torch.no_grad():
                se_d, (qm, qs) = dyn(sd, a_t, vel_t, se_d)
                sd = dyn.sample(qm, qs)
                ee_d, (em, es) = envm(senv, vel_t, scan_t, ee_d)
                senv = envm.sample(em, es)
            done = done or trunc

        all_eps[f'ep{ep}'] = np.asarray(rec, dtype=np.float32)
        env.get_logger().info(
            f'[patrol] ep{ep}: {t} steps, {patches_done} patches, '
            f'ret {ret/max(t,1):+.1f}/step')

    env.close()
    env.destroy_node()
    rclpy.try_shutdown()
    np.savez(args.out, **all_eps)
    print('HIERARCHICAL_PATROL_DONE', flush=True)


if __name__ == '__main__':
    main()
