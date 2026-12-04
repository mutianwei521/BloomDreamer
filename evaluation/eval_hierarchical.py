#!/usr/bin/env python3
"""eval_hierarchical.py v3 — Hierarchical deployment wrapper:
  SEARCH : fluorometer reads no bloom -> privileged transit to nearest patch
  CIRCLE : bloom contact -> trained actor (gen17d)
  RE-ACQUIRE : sliding-window bloom-contact < 10% -> back to SEARCH

Gating uses ONLY realistic onboard sensing: the fluorometer concentration
c_local and the scan+c_local-derived signed distance. The lidar scan alone
is NOT used for gating (it sees shorelines, not bloom).
Saves per-episode trajectory + field snapshot (log_episodes format)."""
import argparse
import math
from collections import deque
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
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out',
                    default='/root/dual_rssm_data/stat_hierarchical.npz')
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

    SEARCH, CIRCLE = 0, 1
    W = 400          # sliding window length (steps) for bloom contact
    CIRCLE_MIN = 0.03  # min bloom-contact fraction to stay in CIRCLE

    out_eps, out_fields = {}, {}
    for ep in range(args.episodes):
        obs = env.reset()
        if have_srv:
            C, xs, ys = snapshot()
            out_fields[f'f{ep}'] = C
            print(f'[hier] ep {ep}: field snapshot done', flush=True)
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

        state = SEARCH
        transit_target = None
        rec = []
        contact = deque(maxlen=W)   # 1 if c_local >= thr else 0
        ret, t, done = 0.0, 0, False

        def actor_action():
            with torch.no_grad():
                return actor.sample(torch.cat([senv, sd], -1),
                                    deterministic=True)[0].cpu().numpy()

        while not done and t < args.steps:
            px, py, pyaw = env.pose if env.pose is not None else (0, 0, 0)
            rec.append((px, py, math.cos(pyaw), math.sin(pyaw), 0.0))

            c_local = info.get('c_local', 0.0) if t > 0 else 0.0
            on_bloom = (c_local == c_local) and c_local >= env.threshold

            if state == SEARCH:
                if on_bloom:
                    state = CIRCLE
                    contact.clear()   # window counts CIRCLE-mode steps only
                    print(f'  [ep {ep}] bloom contact t={t} -> CIRCLE',
                          flush=True)
                    a = actor_action()
                else:
                    if transit_target is None or t % 50 == 0:
                        transit_target = None
                        best_d = 1e9
                        for r in (30, 60, 100, 150, 200, 250):
                            for k in range(24):
                                ang2 = 2 * math.pi * k / 24
                                qx = px + r * math.cos(ang2)
                                qy = py + r * math.sin(ang2)
                                q = env.query(qx, qy)
                                if (q and q.in_water
                                        and q.concentration >= env.threshold
                                        and r < best_d):
                                    best_d = r
                                    transit_target = (qx, qy)
                            if transit_target is not None:
                                break
                    if transit_target is not None:
                        dx = transit_target[0] - px
                        dy = transit_target[1] - py
                        if math.hypot(dx, dy) < 8.0:
                            state = CIRCLE
                            print(f'  [ep {ep}] arrived t={t} -> CIRCLE',
                                  flush=True)
                            a = actor_action()
                        else:
                            desired = math.atan2(dy, dx)
                            ye = ((desired - pyaw + math.pi)
                                  % (2 * math.pi)) - math.pi
                            steer = float(np.clip(1.2 * ye, -1.0, 1.0))
                            base = 0.8
                            a = np.array([base - 0.6 * steer,
                                          base + 0.6 * steer])
                    else:
                        a = np.array([0.5, 0.35])  # expanding-spiral fallback
            else:  # CIRCLE
                frac = (sum(contact) / len(contact)) if contact else 1.0
                if len(contact) >= W and frac < CIRCLE_MIN:
                    state = SEARCH
                    transit_target = None
                    print(f'  [ep {ep}] contact {frac:.0%} at t={t}'
                          f' -> SEARCH', flush=True)
                a = actor_action()

            obs, r, done, trunc, info = env.step(a)
            ret += r
            t += 1
            c_now = info.get('c_local', 0.0)
            contact.append(1 if (c_now == c_now and
                                 c_now >= env.threshold) else 0)
            rec[-1] = (rec[-1][0], rec[-1][1], rec[-1][2], rec[-1][3],
                       float(info.get('d_signed', obs[-1])))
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

        out_eps[f'ep{ep}'] = np.array(rec, dtype=np.float32)
        print(f'[hier ep {ep}]: ret {ret / max(t, 1):+.2f}/step '
              f'({t} steps)', flush=True)

    env.close(); env.destroy_node()
    if have_srv:
        qnode.destroy_node()
    rclpy.try_shutdown()

    out = dict(out_eps)
    out.update(out_fields)
    if have_srv:
        out['fx'], out['fy'] = xs, ys
    np.savez(args.out, **out)
    print('HIERARCHICAL_DONE', flush=True)


if __name__ == '__main__':
    main()
