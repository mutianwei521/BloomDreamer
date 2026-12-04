#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""patrol_eval.py — Multi-patch patrol evaluation.

Uses the EXACT same actor/latent-state infrastructure as log_episodes.py
(which is proven to work), but adds a hierarchical patrol wrapper:
  CIRCLE: actor controls the boat (proven 79-100% containment)
  TRANSIT: simple waypoint navigation to the next unvisited patch
  → CIRCLE: resume actor control at the new patch

The env is UNCHANGED (patrol_mode=False) — the patrol logic is purely
in the action-selection wrapper above the actor.
"""
import argparse
import math

import numpy as np
import torch

import rclpy
from tf2_msgs.msg import TFMessage

from bloom_env.env import BloomFrontEnv
from train_dual_rssm import RSSM, mlp
from imagine import load_frozen
from dreamer_online import StochasticActor

CIRCLE = 0
TRANSIT = 1


def _find_next_patch(env, x, y, visited):
    """privileged: find the nearest patch NOT in the visited list"""
    best, best_d = None, 1e9
    for r in (50.0, 100.0, 150.0, 200.0, 250.0):
        for k in range(24):
            a = 2 * math.pi * k / 24
            px, py = x + r * math.cos(a), y + r * math.sin(a)
            q = env.query(px, py)
            if q and q.in_water and q.concentration >= env.threshold:
                is_vis = any(math.hypot(px - vp[0], py - vp[1]) < 20.0
                             for vp in visited)
                if not is_vis:
                    d = math.hypot(px - x, py - y)
                    if d < best_d:
                        best_d, best = d, (px, py)
        if best is not None:
            break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt',
                    default='/mnt/d/USV具身20261013/bloom_env_out/server/gen17d.pt')
    ap.add_argument('--world-ckpt',
                    default='/root/dual_rssm_data/server/patches_wm12.pt')
    ap.add_argument('--episodes', type=int, default=4)
    ap.add_argument('--steps', type=int, default=3600)
    ap.add_argument('--front-finder', type=str, default='generic')
    ap.add_argument('--d-mode', type=str, default='nearest')
    ap.add_argument('--w-pen', type=float, default=0.5)
    ap.add_argument('--obs-heading', action='store_true')
    ap.add_argument('--circ-bonus', type=float, default=2.0)
    ap.add_argument('--u-floor', type=float, default=0.5)
    ap.add_argument('--d-scale', type=float, default=2.5)
    ap.add_argument('--snap-x', type=float, default=300.0)
    ap.add_argument('--snap-y', type=float, default=170.0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out',
                    default='/root/dual_rssm_data/patrol_result.npz')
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
    # EXACT same env construction as log_episodes.py
    env = BloomFrontEnv(control_hz=12.0, max_steps=args.steps,
                        world='madine_train',
                        total_curriculum_steps=10_000_000,
                        front_finder=args.front_finder,
                        d_mode=args.d_mode,
                        w_pen=args.w_pen,
                        obs_heading=args.obs_heading,
                        circ_bonus=args.circ_bonus,
                        u_floor=args.u_floor,
                        d_scale=args.d_scale)

    # field snapshot service
    from bloom_interfaces.srv import BloomQuery
    qnode = rclpy.create_node('field_snap')
    cli = qnode.create_client(BloomQuery, '/bloom/query')
    have_srv = cli.wait_for_service(timeout_sec=5.0)

    def snapshot():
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
            print(f'[patrol] ep {ep}: field snapshot done', flush=True)

        # posterior-filter initial state (same as log_episodes.py)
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

        # patrol state — TIME-BASED phase switching (no lap-detection dependency)
        # the actor circles at ~12m standoff which exceeds the env's 8m
        # angular-progress activation range, so info['lap'] never fires.
        # Instead, we circle for PHASE_STEPS (enough for ≥1 orbit) then switch.
        PHASE_STEPS = 600   # ~50s at 12Hz, enough for at least one orbit
        state = CIRCLE
        visited = []
        transit_target = None
        phase_start = 0
        rec = []
        ret, t, done = 0.0, 0, False

        while not done and t < args.steps:
            px, py, pyaw = env.pose if env.pose is not None else (0, 0, 0)

            # ---- action selection with patrol wrapper ----
            if state == CIRCLE:
                # actor controls (identical to log_episodes.py)
                with torch.no_grad():
                    a = actor.sample(torch.cat([senv, sd], -1),
                                     deterministic=True)[0].cpu().numpy()
            elif state == TRANSIT and transit_target is not None:
                dx = transit_target[0] - px
                dy = transit_target[1] - py
                d = math.hypot(dx, dy)
                if d < 8.0:
                    # arrived at new patch → resume circling
                    state = CIRCLE
                    env._circ_angle = 0.0
                    transit_target = None
                    print(f'[patrol] ep {ep}: arrived at patch '
                          f'#{len(visited)+1} at ({px:.0f},{py:.0f})',
                          flush=True)
                    with torch.no_grad():
                        a = actor.sample(torch.cat([senv, sd], -1),
                                         deterministic=True)[0].cpu().numpy()
                else:
                    # waypoint navigation
                    desired = math.atan2(dy, dx)
                    ye = (desired - pyaw + math.pi) % (2*math.pi) - math.pi
                    steer = float(np.clip(1.5*ye, -1.0, 1.0))
                    a = np.array([0.8 - 0.5*steer, 0.8 + 0.5*steer])
            else:
                with torch.no_grad():
                    a = actor.sample(torch.cat([senv, sd], -1),
                                     deterministic=True)[0].cpu().numpy()

            # record (x, y, yaw, d, return, state, patches_done)
            rec.append((px, py, pyaw, float(obs[-1]), ret, state,
                        len(visited)))

            # step (identical to log_episodes.py)
            obs, r, done, trunc, info = env.step(a)
            ret += r
            t += 1

            # check for phase completion (time-based, not lap-based)
            if state == CIRCLE and (t - phase_start) >= PHASE_STEPS:
                # find current patch center for tracking
                cur_center = None
                cur_c = -1.0
                for r2 in (12.0, 20.0, 30.0):
                    for k2 in range(12):
                        a2 = 2*math.pi*k2/12
                        qx = px + r2*math.cos(a2)
                        qy = py + r2*math.sin(a2)
                        q2 = env.query(qx, qy)
                        if (q2 and q2.in_water
                                and q2.concentration > cur_c):
                            cur_c, cur_center = q2.concentration, (qx, qy)
                    if cur_center and cur_c >= env.threshold:
                        break
                if cur_center:
                    visited.append(cur_center)
                state = TRANSIT
                transit_target = _find_next_patch(env, px, py, visited)
                phase_start = t
                print(f'[patrol] ep {ep}: PHASE complete at t={t} '
                      f'({len(visited)} patches done), '
                      f'next: {transit_target}', flush=True)

            # update latent state (identical to log_episodes.py)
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

        rec.append((px, py, pyaw, float(obs[-1]), ret, state, len(visited)))
        arr = np.asarray(rec, dtype=np.float32)
        eps[f'ep{ep}'] = arr
        ps = ret / max(t, 1)
        print(f'[patrol] ep {ep}: {t} steps, {len(visited)} patches '
              f'completed, return {ret:.1f} ({ps:+.2f}/step)', flush=True)

    env.close()
    env.destroy_node()
    qnode.destroy_node()
    rclpy.try_shutdown()

    out = dict(eps)
    out.update(fields)
    if have_srv:
        out['fx'], out['fy'] = xs, ys
    np.savez(args.out, **out)
    print(f'saved {args.out} ({len(eps)} eps, {len(visited)} patches total)',
          flush=True)
    print('PATROL_EVAL_DONE', flush=True)


if __name__ == '__main__':
    main()
