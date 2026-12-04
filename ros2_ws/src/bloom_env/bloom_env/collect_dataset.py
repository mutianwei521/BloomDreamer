#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""collect_dataset.py — step 5 data collection for the Dual-RSSM world models.

Collects episodes in BloomFrontEnv (heuristic front-homing + exploration
noise + a fraction of fully random episodes) and saves one npz per run:

    obs      (T, n_beams+4)   full observation vectors
    actions  (T, 2)           thruster commands in [-1, 1]
    rewards  (T,)
    vel      (T, 3)           body velocities (u, v, w)
    pose     (T, 3)           world (x, y, yaw)
    dones    (T,)
    episode  (T,)             episode index

usage: ros2 run bloom_env collect_dataset --episodes 20 --steps 300 \
          --world madine_train --out /root/dual_rssm_data/dataset.npz
"""
import argparse
import math
import os
import time

import numpy as np

import rclpy

from bloom_env.env import BloomFrontEnv
from bloom_env.random_demo import heuristic_action


_last_n = [0.0, 1.0]      # memory of the last reliable front normal
_last_n_ok = [False]
_patrol_visited = []      # patrol: visited patch centroids this episode
_patrol_seeking = [False] # patrol: True = heading to next unvisited patch


def _find_next_unvisited(env, x, y, visited, max_r=250.0):
    """privileged: scan for the nearest patch NOT in the visited list"""
    best, best_d = None, 1e9
    for r in (50.0, 100.0, 150.0, 200.0, 250.0):
        for k in range(24):
            a = 2 * math.pi * k / 24
            px, py = x + r * math.cos(a), y + r * math.sin(a)
            q = env.query(px, py)
            if q and q.in_water and q.concentration >= env.threshold:
                # check not visited
                is_vis = any(math.hypot(px - vp[0], py - vp[1]) < 20.0
                             for vp in visited)
                if not is_vis:
                    d = math.hypot(px - x, py - y)
                    if d < best_d:
                        best_d, best = d, (px, py)
        if best is not None:
            break
    return best


def _homing_search(env, x, y, inside):
    """privileged coarse search toward the nearest boundary: prefer a ring
    sample that CROSSES the threshold (boundary within that radius); else
    steer toward the concentration extremum (max c outside, min c inside —
    well-defined even when samples saturate). Fixes 'lost in flat water',
    'wrong side of the belt' and 'stuck inside a patch'."""
    best_c = (2.0 if inside else -1.0)      # extremum init by side
    best_dir = None
    for r in (30.0, 60.0, 100.0, 150.0):
        cross_c, cross_dir = None, None
        for k in range(16):
            a = 2 * math.pi * k / 16
            px, py = x + r * math.cos(a), y + r * math.sin(a)
            q = env.query(px, py)
            if q is None or not q.in_water or q.concentration != q.concentration:
                continue
            c = q.concentration
            d = (px - x, py - y)
            if (c >= env.threshold) != inside:          # boundary within r
                if cross_c is None or abs(c - env.threshold) < abs(cross_c - env.threshold):
                    cross_c, cross_dir = c, d
            elif inside:
                if c < best_c:
                    best_c, best_dir = c, d
            else:
                if c > best_c:
                    best_c, best_dir = c, d
        if cross_dir is not None:
            n = math.hypot(*cross_dir) or 1.0
            return cross_dir[0] / n, cross_dir[1] / n
    if best_dir is None:
        return None
    n = math.hypot(*best_dir) or 1.0
    return best_dir[0] / n, best_dir[1] / n


def expert_action(env):
    """privileged demonstrator with MULTI-PATCH PATROL support.
    Circles the current patch; when the env marks it visited (lap complete),
    actively navigates to the nearest UNVISITED patch."""
    x, y, yaw = env.pose
    q = env.query(x, y)
    u = env._vel[0]

    # ---- PATROL: check if current patch is already visited ----
    if getattr(env, 'patrol_mode', False) and env._visited_patches:
        # find the nearest concentration max around us
        cur_center = None
        cur_c = -1.0
        for r2 in (12.0, 20.0, 30.0):
            for k2 in range(12):
                a2 = 2 * math.pi * k2 / 12
                px2, py2 = x + r2 * math.cos(a2), y + r2 * math.sin(a2)
                q2 = env.query(px2, py2)
                if q2 and q2.in_water and q2.concentration > cur_c:
                    cur_c, cur_center = q2.concentration, (px2, py2)
            if cur_center and cur_c >= env.threshold:
                break
        if cur_center is not None:
            is_visited = any(
                math.hypot(cur_center[0] - vp[0], cur_center[1] - vp[1]) < 20.0
                for vp in env._visited_patches)
            if is_visited:
                # current patch is done — seek the NEXT unvisited patch
                _patrol_seeking[0] = True
                target = _find_next_unvisited(env, x, y, env._visited_patches)
                if target is not None:
                    dx, dy = target[0] - x, target[1] - y
                    desired = math.atan2(dy, dx)
                    yaw_err = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
                    steer = float(np.clip(1.5 * yaw_err, -1.0, 1.0))
                    base = float(np.clip(0.5 + 0.5 * (env.vt - u), 0.2, 1.0))
                    return np.array([base - 0.6 * steer, base + 0.6 * steer])
                else:
                    # no more unvisited patches found — all done, cruise
                    return np.array([0.3, 0.2])
            else:
                _patrol_seeking[0] = False

    # ---- NORMAL: gradient-following circle behavior (same as before) ----
    if q is None or not q.in_water or q.concentration != q.concentration:
        # fallback: plain cruise while turning gently
        return np.array([0.4, 0.25])
    gx, gy = q.gradient
    gnorm = math.hypot(gx, gy)
    if gnorm >= 0.002:
        # reliable gradient: remember the normal into the bloom
        _last_n[0], _last_n[1] = gx / gnorm, gy / gnorm
        _last_n_ok[0] = True
    elif abs(q.concentration - env.threshold) > 0.2:
        # flat water far from any edge: home toward the nearest boundary
        h = _homing_search(env, x, y,
                             inside=q.concentration >= env.threshold)
        if h is not None:
            desired = math.atan2(h[1], h[0])
            yaw_err = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
            steer = float(np.clip(1.2 * yaw_err, -1.0, 1.0))
            base = float(np.clip(0.3 + 0.7 * (env.vt - u), 0.1, 1.0))
            return np.array([base - 0.6 * steer, base + 0.6 * steer])
    if not _last_n_ok[0]:
        return np.array([0.4, 0.25])
    nx, ny = _last_n
    # signed deviation along the normal; saturates in the flat interiors.
    # aim 3 m INSIDE the edge (fluorometer sampling band), matching the
    # reward's d_scale=4 m length scale
    d = max(-8.0, min(8.0, (q.concentration - env.threshold)
                      / max(gnorm, 0.002))) - 3.0
    tx, ty = -ny, nx                           # tangent, bloom on starboard
    # heading: along the tangent, nudged back toward the isoline; deep inside
    # the flat bloom/clean water the strong -(d/5)*n term drives back out
    dx = tx - (d / 5.0) * nx
    dy = ty - (d / 5.0) * ny
    desired = math.atan2(dy, dx)
    yaw_err = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
    steer = float(np.clip(1.5 * yaw_err, -1.0, 1.0))
    base = float(np.clip(0.2 + 0.8 * (env.vt - u), 0.05, 1.0))
    return np.array([base - 0.6 * steer, base + 0.6 * steer])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--hz', type=float, default=12.0)
    ap.add_argument('--world', type=str, default='madine_train')
    ap.add_argument('--random-frac', type=float, default=0.3)
    ap.add_argument('--expert-frac', type=float, default=0.0,
                    help='fraction of privileged-expert episodes')
    ap.add_argument('--noise', type=float, default=0.25)
    ap.add_argument('--d-mode', type=str, default='forward',
                    help="'forward' or 'nearest' (closed patches)")
    ap.add_argument('--w-pen', type=float, default=0.0,
                    help='yaw-rate penalty for anti-spin shaping')
    ap.add_argument('--obs-heading', action='store_true',
                    help='append (sin yaw, cos yaw) to the observation')
    ap.add_argument('--obs-c', action='store_true',
                    help='append fluorometer concentration to the observation')
    ap.add_argument('--circ-bonus', type=float, default=0.0,
                    help='reward per completed 2*pi lap around a patch')
    ap.add_argument('--u-floor', type=float, default=0.0,
                    help='extra penalty when surge u stays below this')
    ap.add_argument('--d-scale', type=float, default=4.0,
                    help='reward length scale for the front deviation term')
    ap.add_argument('--patrol-mode', action='store_true',
                    help='after completing a lap, seek the next unvisited patch')
    ap.add_argument('--front-finder', type=str, default='belt',
                    help="'belt' (single front) or 'generic' (closed patches)")
    ap.add_argument('--out', type=str,
                    default='/root/dual_rssm_data/dataset.npz')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = np.random.default_rng(7)

    rclpy.init()
    env = BloomFrontEnv(control_hz=args.hz, max_steps=args.steps,
                        world=args.world,
                        front_finder=args.front_finder,
                        d_mode=args.d_mode,
                        w_pen=args.w_pen,
                        obs_heading=args.obs_heading,
                        obs_c=args.obs_c,
                        circ_bonus=args.circ_bonus,
                        u_floor=args.u_floor,
                        d_scale=args.d_scale,
                        patrol_mode=args.patrol_mode)

    chunks = []
    for ep in range(args.episodes):
        obs = env.reset()
        kind = 'heuristic'
        ep_data = {'obs': [obs], 'actions': [], 'rewards': [],
                   'vel': [], 'pose': [], 'dones': [], 'episode': []}
        done, steps, ret = False, 0, 0.0
        t0 = time.time()
        while not done and steps < args.steps:
            r = rng.uniform()
            if r < args.expert_frac:
                act = expert_action(env)
                act = np.clip(act + rng.normal(0, 0.06, 2), -1.0, 1.0)
                kind = 'expert'
            elif r < args.expert_frac + args.random_frac:
                act = rng.uniform(-1.0, 1.0, 2)
                kind = 'random'
            else:
                act = heuristic_action(env, obs)
                act = np.clip(act + rng.normal(0, args.noise, 2), -1.0, 1.0)
                kind = 'heuristic'
            obs, r, done, trunc, info = env.step(act)
            ret += r
            steps += 1
            ep_data['actions'].append(act)
            ep_data['rewards'].append(r)
            ep_data['vel'].append(list(env._vel))
            ep_data['pose'].append(list(info['pose']))
            ep_data['dones'].append(done or trunc)
            ep_data['episode'].append(ep)
            ep_data['obs'].append(obs)
            done = done or trunc
        chunk = {k: np.asarray(v, dtype=np.float32) for k, v in ep_data.items()}
        chunks.append(chunk)
        env.get_logger().info(
            f"[{ep + 1}/{args.episodes}] {kind} "
            f"steps {steps} return {ret:.1f} wall {time.time() - t0:.0f}s "
            f"sim {env.sim_time:.0f}s")

    data = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
    np.savez_compressed(args.out, **data)
    env.get_logger().info(
        f"saved {data['obs'].shape[0]} transitions to {args.out} "
        f"(obs {data['obs'].shape}, actions {data['actions'].shape})")
    env.close()
    env.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
