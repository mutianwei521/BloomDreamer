#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""random_demo.py — run episodes in BloomFrontEnv with a random or heuristic
bang-bang policy; log per-step CSV and per-episode summary; save trajectory.

usage:  ros2 run bloom_env random_demo --episodes 2 --steps 60 [--random]
        (needs the full stack from scripts/run_integration_test.sh running)
"""
import argparse
import csv
import os
import time

import numpy as np

import rclpy

from bloom_env.env import BloomFrontEnv


def heuristic_action(env, obs):
    """tighter front-homing controller: high-gain steering on the signed
    deviation, throttle closes the speed gap toward vt."""
    d_signed = float(obs[-1]) * 20.0            # env normalizes by 20 m
    u = float(obs[-4]) * 2.0                    # forward velocity estimate
    steer = np.clip(d_signed / 3.0, -1.0, 1.0)  # strong pull toward the front
    base = float(np.clip(0.25 + 0.75 * (env.vt - u), 0.1, 1.0))
    left = base - 0.55 * steer
    right = base + 0.55 * steer
    return np.array([left, right])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=2)
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--hz', type=float, default=6.0)
    ap.add_argument('--world', type=str, default='madine')
    ap.add_argument('--random', action='store_true')
    args = ap.parse_args()

    out_dir = os.path.expanduser('~/bloom_env_out')
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'steps.csv')
    summary = []

    rclpy.init()
    env = BloomFrontEnv(control_hz=args.hz, max_steps=args.steps,
                        world=args.world)
    rng = np.random.default_rng(0)

    with open(csv_path, 'w', newline='') as f:
        wcsv = csv.writer(f)
        wcsv.writerow(['episode', 'step', 'reward', 'rv', 'rd', 'd_front',
                       'u', 'c_local', 'x', 'y'])
        for ep in range(args.episodes):
            obs = env.reset()
            ret, steps, done = 0.0, 0, False
            t0 = time.time()
            while not done and steps < args.steps:
                act = (rng.uniform(-1, 1, 2) if args.random
                       else heuristic_action(env, obs))
                obs, r, done, trunc, info = env.step(act)
                ret += r
                steps += 1
                x, y, _ = info['pose']
                wcsv.writerow([ep, steps, f"{r:.3f}", f"{info['rv']:.3f}",
                               f"{info['rd']:.3f}", f"{info['d_front']:.1f}",
                               f"{info['u_fwd']:.2f}",
                               f"{info.get('c_local', float('nan')):.3f}",
                               f"{x:.1f}", f"{y:.1f}"])
                done = done or trunc
            wall = time.time() - t0
            summary.append((ep, steps, ret, wall))
            env.get_logger().info(
                f'EPISODE {ep}: steps {steps}, return {ret:.2f}, '
                f'wall {wall:.0f}s, sim {env.sim_time:.0f}s')

    np.save(os.path.join(out_dir, 'summary.npy'), np.array(summary))
    print('episode summaries (ep, steps, return, wall_s):')
    for row in summary:
        print('  ', row)
    print(f'step log: {csv_path}')
    env.close()
    env.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
