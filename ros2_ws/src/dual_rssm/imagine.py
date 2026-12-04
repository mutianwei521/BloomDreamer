#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""imagine.py — step 6: latent imagination ("dreaming") training of the Actor.

Loads the frozen Dual-RSSM checkpoint (dynamics + environment + reward head)
and trains an Actor / Value pair purely inside the latent space:

  seed   : posterior-filter both RSSMs over a real trajectory window
  dream  : for H=15 steps
             a_t        = Actor(S_env, S_dyn)                    (trainable)
             S_dyn      <- frozen Dynamics RSSM prior(S_dyn, a)  (gradients
                           still flow through its INPUTS — frozen != cut)
             x_hat      = dyn decoder(S_dyn)   -> velocity estimate
             S_env      <- frozen Environment RSSM prior(S_env, x_hat)
             r_t        = reward head(S_env, S_dyn)
             v_t        = Value(S_env, S_dyn)
  return : lambda-returns (gamma 0.99, lambda 0.95); analytic gradients
           update Actor (maximize) and Value (regress).

usage: python3 imagine.py --ckpt /root/dual_rssm_data/dual_rssm.pt \
        --data /root/dual_rssm_data/dataset.npz --epochs 2000 --device cuda
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dual_rssm import RSSM, mlp, kl_normal


class Actor(nn.Module):
    def __init__(self, lat, n_act, hidden=200):
        super().__init__()
        self.net = mlp([lat, hidden, hidden, n_act])
        self.scale = nn.Parameter(torch.tensor([0.3, 0.3]))

    def forward(self, s):
        return torch.tanh(self.net(s)) * 0.9


class Value(nn.Module):
    def __init__(self, lat, hidden=200):
        super().__init__()
        self.net = mlp([lat, hidden, hidden, 1])

    def forward(self, s):
        return self.net(s).squeeze(-1)


def load_frozen(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    vel_size, act_size = ck['vel_size'], ck['act_size']
    # obs = scan + d (+ sin/cos heading when the checkpoint was trained
    # with --obs-heading); prefer the recorded obs_size
    scan_lat = ck['scan_size'] + 1
    dyn = RSSM(vel_size, act_size).to(device)
    dyn.load_state_dict(ck['dyn'])
    dyn_dec = mlp([dyn.stoch, 200, vel_size]).to(device)
    dyn_dec.load_state_dict(ck['dyn_dec'])
    env = RSSM(scan_lat, vel_size).to(device)
    env.load_state_dict(ck['env'])
    env_dec = mlp([env.stoch, 400, 300, scan_lat]).to(device)
    env_dec.load_state_dict(ck['env_dec'])
    rew = mlp([env.stoch + dyn.stoch, 200, 200, 1]).to(device)
    rew.load_state_dict(ck['rew_dec'])
    for m in (dyn, dyn_dec, env, env_dec, rew):
        for p in m.parameters():
            p.requires_grad_(False)
    return dyn, dyn_dec, env, env_dec, rew


def seed_latents(dyn, env, ep, end, device):
    """posterior-filter both RSSMs over ep[:end]; returns detached latents."""
    obs, act, vel = ep[0], ep[1], ep[2]
    scan_lat_in = torch.cat(
        [obs[:, vel_size:vel_size + scan_size], obs[:, -1:]], -1)
    se_d, se_s = dyn.initial(1, device)
    ee_d, ee_s = env.initial(1, device)
    sd, senv = se_s, ee_s
    with torch.no_grad():
        for t in range(end):
            nd, (qm, qs) = dyn(sd, act[t:t + 1], vel[t:t + 1], se_d)
            sd = dyn.sample(qm, qs)
            se_d = nd
            ed, (em, es) = env(senv, vel[t:t + 1], scan_lat_in[t:t + 1], ee_d)
            senv = env.sample(em, es)
            ee_d = ed
    return senv.detach(), sd.detach(), ee_d.detach(), se_d.detach()


def main():
    global vel_size, scan_size
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/root/dual_rssm_data/dual_rssm.pt')
    ap.add_argument('--data', default='/root/dual_rssm_data/dataset.npz')
    ap.add_argument('--epochs', type=int, default=3000)
    ap.add_argument('--horizon', type=int, default=15)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--seed-window', type=int, default=50)
    ap.add_argument('--device',
                    default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default='/root/dual_rssm_data')
    args = ap.parse_args()

    device = torch.device(args.device)
    print(f'device: {device}')
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))

    dyn, dyn_dec, env, env_dec, rew = load_frozen(args.ckpt, device)
    d = np.load(args.data)
    obs_all = torch.tensor(d['obs'], dtype=torch.float32, device=device)
    act_all = torch.tensor(d['actions'], dtype=torch.float32, device=device)
    vel_all = torch.tensor(d['vel'], dtype=torch.float32, device=device)
    ep_ids = d['episode']
    episodes = []
    for e in np.unique(ep_ids):
        idx = np.where(ep_ids == e)[0]
        if len(idx) > args.seed_window + args.horizon + 5:
            episodes.append((obs_all[idx], act_all[idx], vel_all[idx]))
    vel_size = d['vel'].shape[1]
    scan_size = d['obs'].shape[1] - vel_size - 1
    print(f'{len(episodes)} episodes, vel {vel_size}, scan {scan_size}')

    lat = dyn.stoch + env.stoch
    actor = Actor(lat, act_all.shape[-1]).to(device)
    value = Value(lat).to(device)
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-4)
    opt_v = torch.optim.Adam(value.parameters(), lr=1e-3)
    rng = np.random.default_rng(3)

    curve_path = os.path.join(args.out, 'imagination_curve.csv')
    fcsv = open(curve_path, 'w', newline='')
    w = csv.writer(fcsv)
    w.writerow(['epoch', 'imagined_return', 'value_mse'])
    H = args.horizon

    t0 = time.time()
    for epoch in range(args.epochs):
        ep = episodes[rng.integers(len(episodes))]
        end = int(rng.integers(args.seed_window, len(ep[0]) - 2))
        senv, sd, ee_d, se_d = seed_latents(dyn, env, ep, end, device)

        # ---- H-step differentiable dream ----
        rs, vs = [], []
        for t in range(H):
            s = torch.cat([senv, sd], -1)
            a = actor(s)
            nd, (pm, ps) = dyn.prior(sd, a, se_d)
            sd = pm + ps * torch.randn_like(ps)         # reparam sample
            se_d = nd
            x_hat = dyn_dec(sd)                          # decoded velocity
            ed, (em, es) = env.prior(senv, x_hat, ee_d)
            senv = em + es * torch.randn_like(es)
            ee_d = ed
            st = torch.cat([senv, sd], -1)
            rs.append(rew(st).squeeze(-1))
            vs.append(value(st))
        v_last = value(torch.cat([senv, sd], -1))

        # lambda-returns (values detached: actor gradient flows through the
        # reward chain only — standard dreamer, avoids the inplace-update
        # conflict with the value optimizer step)
        R = [None] * (H + 1)
        G = v_last.detach()
        R[H] = G
        rs_t, vs_t = torch.stack(rs), torch.stack(vs)
        vs_d = vs_t.detach()
        for t in reversed(range(H)):
            G = rs_t[t] + args.gamma * (
                args.lam * G + (1 - args.lam) * vs_d[t])
            R[t] = G
        returns = torch.stack([R[t] for t in range(H)])   # (H,)

        v_loss = F.mse_loss(vs_t, returns.detach())
        a_loss = -returns.mean()
        # single backward over the shared st-activation chain (two separate
        # backwards would free it twice)
        opt_v.zero_grad(); opt_a.zero_grad()
        (v_loss + a_loss).backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt_v.step(); opt_a.step()

        if epoch % max(1, args.epochs // 20) == 0:
            print(f'[dream] epoch {epoch:5d}  imagined return '
                  f'{float(returns.mean()):8.3f}  value mse '
                  f'{float(v_loss):.3f}', flush=True)
        w.writerow([epoch, float(returns.mean()), float(v_loss)])

    fcsv.close()
    print(f'dreamed for {time.time() - t0:.0f}s on {device}')
    torch.save({'actor': actor.state_dict(), 'value': value.state_dict()},
               os.path.join(args.out, 'actor_imagination.pt'))
    first = np.loadtxt(curve_path, delimiter=',', skiprows=1)
    print(f'imagined return: first10 {first[:10, 1].mean():.2f} -> '
          f'last10 {first[-10:, 1].mean():.2f}')
    print('IMAGINATION_DONE')


if __name__ == '__main__':
    main()
