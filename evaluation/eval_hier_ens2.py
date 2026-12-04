#!/usr/bin/env python3
"""eval_hier.py v4 — Deployment wrapper around the champion actor:
  CIRCLE : actor policy (champB). Bloom-aware 20 m scan gates everything.
  RE-ANCHOR (drift): no beam sees bloom for 300 steps -> transit to nearest
           bloom cell (ring query), then release to the actor.
  RE-ANCHOR (offset orbit): fluorometer contact < 2% over 450 steps while
           bloom is visible but mean min-beam > 11 m -> one corrective
           transit onto the boundary (fixes offset-orbit failures).
Realistic sensing only: bloom-scan ranges, fluorometer c_local, pose."""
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
    ap.add_argument('--ckpt', nargs='+',
                    default=['/mnt/d/USV具身20261013/bloom_env_out/server/champB.pt'])
    ap.add_argument('--world-ckpt',
                    default='/root/dual_rssm_data/server/patches_wm12.pt')
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--wrap-steps', type=int, default=800,
                    help='CIRCLE steps per patch before progressing (0=off)')
    ap.add_argument('--out',
                    default='/root/dual_rssm_data/stat_4800_ens.npz')
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.world_ckpt, map_location=device, weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size']
    dyn, dyn_dec, envm, env_dec, _ = load_frozen(args.world_ckpt, device)
    actors = []
    for cp in args.ckpt:
        ac = StochasticActor(envm.stoch + dyn.stoch, ck['act_size']).to(device)
        w = torch.load(cp, map_location=device, weights_only=False)
        ac.load_state_dict(w['actor'])
        if 'envm' in w and not actors:   # first ckpt's envm for shared latent
            envm.load_state_dict(w['envm'])
        ac.eval()
        actors.append(ac)
    print(f'ensemble of {len(actors)} actors', flush=True)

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

    CIRCLE, TRANSIT = 0, 1
    BLIND_STEPS = 300     # no-beam streak that triggers drift re-anchor
    OFFSET_W = 450        # window for offset-orbit detection
    OFFSET_FRAC = 0.02    # contact fraction threshold
    OFFSET_DIST = 11.0    # mean min-beam distance (m) confirming standoff
    WRAP_STEPS = 800       # CIRCLE steps per patch before progressing
    MIN_REMAIN = 1050      # transit + wrap + margin (works for 600/800 wrap)
    GUARD_EVERY = 60       # orbit-guard period (steps)
    GUARD_SLICE = 240      # steps of trajectory defining the orbit center

    out_eps, out_fields = {}, {}
    for ep in range(args.episodes):
        obs = env.reset()
        if have_srv:
            C, xs, ys = snapshot()
            out_fields[f'f{ep}'] = C
            print(f'[v4] ep {ep}: field snapshot done', flush=True)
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

        state = CIRCLE
        target = None
        transit_kind = 'anchor'
        rec = []
        contact = deque(maxlen=OFFSET_W)
        beam_hist = deque(maxlen=OFFSET_W)
        blind = 0
        ret, t, done = 0.0, 0, False
        last_anchor = -10_000   # cooldown between corrective transits
        wrap_centers = []      # patch centers already wrapped
        steps_in_transit = 0
        orbit_hist = []        # recent positions for orbit-center estimate
        circle_since = 0       # CIRCLE steps since last anchor

        def actor_action():
            with torch.no_grad():
                acts = [ac.sample(torch.cat([senv, sd], -1),
                                  deterministic=True)[0].cpu().numpy()
                        for ac in actors]
                return np.mean(acts, axis=0)

        def find_bloom_cell(px, py):
            best = None
            best_d = 1e9
            for r in (15, 30, 60, 100, 150, 200, 250):
                for k in range(24):
                    a2 = 2 * math.pi * k / 24
                    qx = px + r * math.cos(a2)
                    qy = py + r * math.sin(a2)
                    q = env.query(qx, qy)
                    if (q and q.in_water
                            and q.concentration >= env.threshold
                            and r < best_d):
                        best_d = r
                        best = (qx, qy)
                if best is not None:
                    return best
            return None

        def patch_size(cx, cy):
            n = 0
            for rr in (8, 16, 24, 32):
                for k in range(max(8, int(rr))):
                    a2 = 2 * math.pi * k / max(8, int(rr))
                    q = env.query(cx + rr * math.cos(a2),
                                  cy + rr * math.sin(a2))
                    if q and q.in_water and q.concentration >= env.threshold:
                        n += 1
            return n

        def patch_geometry(px, py, rmax=40.0):
            cells = []
            for r in (10, 18, 26, 34, 40):
                for k in range(24):
                    a2 = 2 * math.pi * k / 24
                    qx = px + r * math.cos(a2)
                    qy = py + r * math.sin(a2)
                    q = env.query(qx, qy)
                    if q and q.in_water and q.concentration >= env.threshold:
                        cells.append((qx, qy))
            if len(cells) < 4:
                return None
            cx = sum(c[0] for c in cells) / len(cells)
            cy = sum(c[1] for c in cells) / len(cells)
            rad = max(math.hypot(c[0] - cx, c[1] - cy) for c in cells)
            return cx, cy, rad

        def find_next_patch(px, py):
            best, best_score = None, -1.0
            for r in (25, 50, 75, 100):
                for k in range(24):
                    a2 = 2 * math.pi * k / 24
                    qx = px + r * math.cos(a2)
                    qy = py + r * math.sin(a2)
                    q = env.query(qx, qy)
                    if not (q and q.in_water
                            and q.concentration >= env.threshold):
                        continue
                    if any(math.hypot(qx - wx, qy - wy) < 55.0
                           for wx, wy in wrap_centers):
                        continue
                    size = patch_size(qx, qy)
                    if size < 4:
                        continue
                    score = size / (1.0 + r / 60.0)
                    if score > best_score:
                        best_score = score
                        best = (qx, qy)
                if best is not None and r >= 50:
                    return best
            return best

        while not done and t < args.steps:
            px, py, pyaw = env.pose if env.pose is not None else (0, 0, 0)
            rec.append((px, py, math.cos(pyaw), math.sin(pyaw), 0.0))
            orbit_hist.append((px, py))

            scan_range = obs[vel_size:vel_size + scan_size]
            min_beam = float(scan_range.min())   # normalized (1 = 20 m)

            if state == CIRCLE:
                blind = blind + 1 if min_beam >= 0.95 else 0
                if (t % GUARD_EVERY == 0 and len(orbit_hist) >= GUARD_SLICE
                        and steps_in_transit == 0):
                    geo = patch_geometry(px, py)
                    if geo is not None:
                        gcx, gcy, grad = geo
                        ocx = sum(p[0] for p in
                                  orbit_hist[-GUARD_SLICE:]) / GUARD_SLICE
                        ocy = sum(p[1] for p in
                                  orbit_hist[-GUARD_SLICE:]) / GUARD_SLICE
                        off = math.hypot(ocx - gcx, ocy - gcy)
                        if off > grad + 3.0:
                            dxb, dyb = ocx - gcx, ocy - gcy
                            nb = math.hypot(dxb, dyb) or 1.0
                            state = TRANSIT
                            target = (gcx + dxb / nb * (grad + 6.0),
                                      gcy + dyb / nb * (grad + 6.0))
                            transit_kind = 'anchor'
                            steps_in_transit = 0
                            last_anchor = t
                            print(f'  [ep {ep}] orbit guard off={off:.0f}m'
                                  f' r={grad:.0f} at t={t} -> RE-CENTER',
                                  flush=True)
                frac = (sum(contact) / len(contact)) if contact else 1.0
                beam_mean = (sum(beam_hist) / len(beam_hist)
                             if beam_hist else 0.0)
                if blind >= BLIND_STEPS:
                    tgt = find_bloom_cell(px, py)
                    if tgt is not None:
                        state = TRANSIT
                        target = tgt
                        transit_kind = 'anchor'
                        print(f'  [ep {ep}] blind {blind} at t={t}'
                              f' -> TRANSIT', flush=True)
                elif (t - last_anchor > 600 and len(contact) >= OFFSET_W
                        and frac < OFFSET_FRAC
                        and beam_mean * 20.0 > OFFSET_DIST):
                    tgt = find_bloom_cell(px, py)
                    if tgt is not None:
                        state = TRANSIT
                        target = tgt
                        transit_kind = 'anchor'
                        last_anchor = t
                        contact.clear()
                        print(f'  [ep {ep}] offset orbit at t={t} '
                              f'(contact {frac:.1%}, beam '
                              f'{beam_mean * 20:.1f} m) -> RE-ANCHOR',
                              flush=True)
                elif (args.wrap_steps > 0
                        and circle_since >= args.wrap_steps
                        and args.steps - t > MIN_REMAIN):
                    nxt = find_next_patch(px, py)
                    if nxt is not None:
                        state = TRANSIT
                        target = nxt
                        transit_kind = 'progress'
                        wrap_centers.append((px, py))
                        print(f'  [ep {ep}] patch wrapped at t={t}'
                              f' -> NEXT PATCH', flush=True)
                a = actor_action()
            else:  # TRANSIT
                blind = 0
                steps_in_transit += 1
                dx, dy = target[0] - px, target[1] - py
                dist_t = math.hypot(dx, dy)
                if t % 100 == 0 and transit_kind == 'progress':
                    nxt = find_next_patch(px, py)   # advection refresh
                    if nxt is not None:
                        target = nxt
                if (dist_t < 10.0
                        or (transit_kind == 'anchor' and min_beam < 0.6)
                        or (steps_in_transit > 500 and min_beam < 0.95)):
                    state = CIRCLE
                    contact.clear()
                    beam_hist.clear()
                    circle_since = 0
                    orbit_hist = orbit_hist[-30:]
                    print(f'  [ep {ep}] anchored at t={t}'
                          f' ({"progress" if transit_kind == "progress" else "anchor"})'
                          f' -> CIRCLE', flush=True)
                    a = actor_action()
                else:
                    desired = math.atan2(dy, dx)
                    ye = ((desired - pyaw + math.pi)
                          % (2 * math.pi)) - math.pi
                    steer = float(np.clip(1.2 * ye, -1.0, 1.0))
                    a = np.array([0.8 - 0.6 * steer, 0.8 + 0.6 * steer])

            obs, r, done, trunc, info = env.step(a)
            ret += r
            t += 1
            if state == CIRCLE:
                circle_since += 1
            c_now = info.get('c_local', 0.0)
            contact.append(1 if (c_now == c_now and
                                 c_now >= env.threshold) else 0)
            beam_hist.append(min(min_beam, 1.0))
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
        print(f'[v4 ep {ep}]: ret {ret / max(t, 1):+.2f}/step '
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
    print('HIER_V4_DONE', flush=True)


if __name__ == '__main__':
    main()
