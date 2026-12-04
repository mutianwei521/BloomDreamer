#!/usr/bin/env python3
"""random_snap.py — random policy, log_episodes format (traj + field)."""
import argparse
import numpy as np

import rclpy
from bloom_env.env import BloomFrontEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', default='/root/dual_rssm_data/snap_random.npz')
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rclpy.init()
    env = BloomFrontEnv(control_hz=12.0, max_steps=args.steps,
                        world='madine_train',
                        total_curriculum_steps=10_000_000,
                        front_finder='generic', d_mode='nearest',
                        w_pen=0.5, obs_heading=True,
                        circ_bonus=2.0, u_floor=0.5)

    from bloom_interfaces.srv import BloomQuery
    qnode = rclpy.create_node('field_snap')
    cli = qnode.create_client(BloomQuery, '/bloom/query')
    have_srv = cli.wait_for_service(timeout_sec=5.0)

    def snapshot():
        xs = np.linspace(-300, 300, 100)
        ys = np.linspace(-170, 170, 56)
        C = np.full((len(ys), len(xs)), np.nan, dtype=np.float32)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                rq = BloomQuery.Request()
                rq.x, rq.y = float(x), float(y)
                fu = cli.call_async(rq)
                rclpy.spin_until_future_complete(qnode, fu, timeout_sec=1.0)
                C[i, j] = fu.result().concentration if fu.done() else np.nan
        return C, xs, ys

    out_eps, out_fields = {}, {}
    for ep in range(args.episodes):
        obs = env.reset()
        if have_srv:
            C, xs, ys = snapshot()
            out_fields[f'f{ep}'] = C
            print(f'[rnd] ep {ep}: snapshot done', flush=True)
        rec = []
        t, done = 0, False
        while not done and t < args.steps:
            px, py, pyaw = env.pose if env.pose is not None else (0, 0, 0)
            a = rng.uniform(-1, 1, 2)
            obs, r, done, trunc, info = env.step(a)
            t += 1
            import math
            rec.append((px, py, math.cos(pyaw), math.sin(pyaw),
                        float(info.get('d_signed', 0.0))))
            done = done or trunc
        out_eps[f'ep{ep}'] = np.array(rec, dtype=np.float32)
        print(f'[rnd ep {ep}]: {t} steps', flush=True)

    env.close(); env.destroy_node()
    if have_srv:
        qnode.destroy_node()
    rclpy.try_shutdown()
    out = dict(out_eps)
    out.update(out_fields)
    if have_srv:
        out['fx'], out['fy'] = xs, ys
    np.savez(args.out, **out)
    print('RANDOM_SNAP_DONE', flush=True)


if __name__ == '__main__':
    main()
