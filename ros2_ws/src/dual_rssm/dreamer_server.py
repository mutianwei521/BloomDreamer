#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dreamer_server.py — big-budget offline continuation of dreamer_online v2.

Runs on the 3090 server, pure torch (NO ROS / Gazebo needed). Warm-starts
from the best local checkpoint (dreamer_online_v2.pt) and scales the two
learning phases that were budget-limited on the laptop:

  fine_tune         env RSSM + reward ensemble (KL-balanced, symlog rewards)
  behavior_learning actor + two-hot critic inside latent imagination
                    (EMA slow target, lambda-returns, frozen dynamics with
                    gradients flowing through its inputs)

Each round saves a checkpoint; the run with the best imagination return is
kept as dreamer_server.pt. Evaluate later in the LOCAL sim via fair_eval.py
(the checkpoint keeps the same keys as dreamer_online_v2.pt).

usage: python3 dreamer_server.py \
    --ckpt  data/dual_rssm.pt --warm data/dreamer_online_v2.pt \
    --data  data/dataset.npz data/dataset2.npz data/dataset3.npz \
    --rounds 8 --finetune-epochs 250 --dream-epochs 25000 \
    --out runs/baseline
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_dual_rssm import RSSM, mlp, kl_normal
from imagine import load_frozen


# ------------------------------------------------ DreamerV3 stabilizers

def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * torch.expm1(torch.abs(x))


N_BINS = 255
Z_MIN, Z_MAX = -8.0, 3.0


def _support(device):
    return torch.linspace(Z_MIN, Z_MAX, N_BINS, device=device)


def twohot(z):
    pos = (z.clamp(Z_MIN, Z_MAX) - Z_MIN) / (Z_MAX - Z_MIN) * (N_BINS - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=N_BINS - 1)
    w = (pos - lo).unsqueeze(-1)
    out = torch.zeros(*z.shape, N_BINS, device=z.device)
    out.scatter_(-1, lo.unsqueeze(-1), (1.0 - w))
    out.scatter_add_(-1, hi.unsqueeze(-1), w)
    return out


def bins_expectation(logits):
    p = torch.softmax(logits, dim=-1)
    return (p * _support(logits.device)).sum(-1)


def ce_twohot(logits, target_z):
    tgt = twohot(target_z)
    return -(tgt * F.log_softmax(logits, dim=-1)).sum(-1).mean()


class ReturnScaler:
    def __init__(self, init=10.0):
        self.scale = float(init)

    def update(self, returns):
        r = np.asarray(returns, dtype=np.float64)
        sl = np.sign(r) * np.log1p(np.abs(r))
        lo, hi = np.percentile(sl, 5), np.percentile(sl, 95)
        rng = float(np.clip(hi - lo, 1.0, 50.0))
        self.scale = 0.9 * self.scale + 0.1 * rng

    def encode(self, r):
        return symlog(r) / self.scale

    def enc_of(self, r):
        """encoded value of a raw scalar (python float in/out)"""
        return float(np.sign(r) * np.log1p(abs(r)) / self.scale)

    def decode(self, z):
        return symexp(z * self.scale).clamp(-100.0, 50.0)


class RewardEnsemble(nn.Module):
    def __init__(self, lat, n=5, hidden=200):
        super().__init__()
        self.heads = nn.ModuleList(
            [mlp([lat, hidden, hidden, N_BINS]) for _ in range(n)])

    def per_head(self, s):
        return torch.stack(
            [bins_expectation(h(s)) for h in self.heads], 0)

    def mean(self, s):
        return self.per_head(s).mean(0)

    def all_logits(self, s):
        return torch.stack([h(s) for h in self.heads], 0)


class StochasticActor(nn.Module):
    def __init__(self, lat, n_act, hidden=200):
        super().__init__()
        self.mu = mlp([lat, hidden, hidden, n_act])
        self.log_std = nn.Parameter(torch.full((n_act,), -0.7))

    def sample(self, s, deterministic=False):
        mu = self.mu(s)
        std = F.softplus(self.log_std).expand_as(mu) + 1e-3
        if deterministic:
            return torch.tanh(mu)
        return torch.tanh(mu + std * torch.randn_like(mu))


class Value(nn.Module):
    def __init__(self, lat, hidden=200):
        super().__init__()
        self.net = mlp([lat, hidden, hidden, N_BINS])
        self.v_lo, self.v_hi = None, None   # physical enc bounds, set later

    def logits(self, s):
        return self.net(s)

    def forward(self, s):
        v = bins_expectation(self.net(s))
        if self.v_lo is not None:
            v = v.clamp(self.v_lo, self.v_hi)
        return v


# ------------------------------------------------ learning phases
# (verbatim from dreamer_online.py — proven on the local runs)

def fine_tune(dyn, envm, env_dec, rew_ens, seqs, vel_size, scan_size,
              device, scaler, epochs, rew_seqs=None, batch=16, seq_len=32,
              lr=3e-4):
    """rew_seqs: optional separate episode pool for the REWARD head only
    (e.g. expert-curated) — the env RSSM still trains on all of seqs.
    Cures the globally-pessimistic ensemble trained on mostly-bad data."""
    params = (list(envm.parameters()) + list(env_dec.parameters())
              + list(rew_ens.parameters()))
    opt = torch.optim.Adam(params, lr=lr)
    r_pool = rew_seqs if rew_seqs is not None else seqs
    n, nr = len(seqs), len(r_pool)
    for epoch in range(epochs):
        # ---- observation / KL branch: all episodes
        idx = np.random.choice(n, size=min(batch, n), replace=False)
        batch_eps = [seqs[i] for i in idx]
        b = len(batch_eps)
        t0 = np.random.randint(0, 32)
        obs_b = torch.stack([e[0][t0:t0 + seq_len] for e in batch_eps])
        vel_b = torch.stack([e[2][t0:t0 + seq_len] for e in batch_eps])
        act_b = torch.stack([e[1][t0:t0 + seq_len] for e in batch_eps])
        scan_b = torch.cat([obs_b[:, :, vel_size:vel_size + scan_size],
                            obs_b[:, :, -1:]], -1)
        deter, stoch = envm.initial(b, device)
        mses, kls = [], []
        for t in range(seq_len):
            nd, (pm, ps) = envm.prior(stoch, vel_b[:, t], deter)
            _, (qm, qs) = envm(stoch, vel_b[:, t], scan_b[:, t], deter)
            samp = envm.sample(qm, qs)
            mses.append(F.mse_loss(env_dec(samp), scan_b[:, t]))
            kls.append(0.8 * kl_normal(qm.detach(), qs.detach(), pm, ps).mean()
                       + 0.2 * kl_normal(qm, qs, pm.detach(), ps.detach()).mean())
            deter, stoch = nd, samp
        v_loss = torch.stack(mses).mean() + torch.stack(kls).mean()
        # ---- reward branch: its own batch from r_pool
        ridx = np.random.choice(nr, size=min(batch, nr), replace=False)
        r_eps = [r_pool[i] for i in ridx]
        rb = len(r_eps)
        t0r = np.random.randint(0, 32)
        obs_r = torch.stack([e[0][t0r:t0r + seq_len] for e in r_eps])
        vel_r = torch.stack([e[2][t0r:t0r + seq_len] for e in r_eps])
        act_r = torch.stack([e[1][t0r:t0r + seq_len] for e in r_eps])
        rew_r = torch.stack([scaler.encode(e[3][t0r:t0r + seq_len])
                             for e in r_eps])
        scan_r = torch.cat([obs_r[:, :, vel_size:vel_size + scan_size],
                            obs_r[:, :, -1:]], -1)
        deter, stoch = envm.initial(rb, device)
        deter_d, sd = dyn.initial(rb, device)
        r_loss = 0.0
        for t in range(seq_len):
            nd, (qm, qs) = envm(stoch, vel_r[:, t], scan_r[:, t], deter)
            stoch = envm.sample(qm, qs)
            deter = nd
            ndd, (dm, ds) = dyn.prior(sd, act_r[:, t], deter_d)
            sd = dyn.sample(dm, ds)
            deter_d = ndd
            logits_all = rew_ens.all_logits(torch.cat([stoch, sd], -1))
            tgt = twohot(rew_r[:, t])
            r_loss = r_loss - (tgt * F.log_softmax(logits_all, -1)).sum(-1).mean()
        r_loss = r_loss / seq_len
        loss = v_loss + r_loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 100.0)
        opt.step()
        if epoch % max(1, epochs // 5) == 0:
            print(f'[finetune] ep {epoch:3d} recon '
                  f'{float(torch.stack(mses).mean()):.4f} kl '
                  f'{float(torch.stack(kls).mean()):.3f} rmse '
                  f'{float(r_loss):.4f}', flush=True)


def behavior_learning(actor, value, value_target, dyn, dyn_dec, envm,
                      rew_ens, seqs, device, vel_size, scan_size, scaler,
                      epochs, H=15, gamma=0.99, lam=0.95, seed_window=50,
                      polyak=0.98, actor_lr=1e-4, log_every=None,
                      optimism=0.0, bc_anchor=0.0, bc_cache=None):
    opt_a = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    opt_v = torch.optim.Adam(value.parameters(), lr=1e-3)
    rng = np.random.default_rng()
    # physical encoded bounds: per-step raw reward lives in [-51, +4]; the
    # lambda-return over the ~1/(1-gamma*lam) step effective horizon lives in
    # [17*r_lo, 17*r_hi]. Clamping DREAM-phase predictions here stops the
    # ensemble/critic from extrapolating below the physical floor on
    # off-distribution seeds (the failure mode that pinned enc at ~-8.3).
    r_lo = scaler.enc_of(-51.0)
    r_hi = scaler.enc_of(4.0)
    v_lo, v_hi = 17.0 * r_lo, 17.0 * r_hi
    value.v_lo, value.v_hi = v_lo, v_hi
    value_target.v_lo, value_target.v_hi = v_lo, v_hi
    if optimism > 0:
        print(f'[dream] optimism: reward = mean + {optimism} * ensemble std',
              flush=True)
    print(f'[dream] enc bounds: reward [{r_lo:+.3f},{r_hi:+.3f}] '
          f'value [{v_lo:+.2f},{v_hi:+.2f}]', flush=True)
    curve, enc_curve = [], []
    if log_every is None:
        log_every = max(1, epochs // 10)
    for epoch in range(epochs):
        e = seqs[int(rng.integers(len(seqs)))]
        obs, act, vel = e[0], e[1], e[2]
        scan_in = torch.cat([obs[:, vel_size:vel_size + scan_size],
                             obs[:, -1:]], -1)
        end = int(rng.integers(seed_window, len(obs) - 2))
        with torch.no_grad():
            se_d, sd = dyn.initial(1, device)
            ee_d, senv = envm.initial(1, device)
            for t in range(end):
                nd, (qm, qs) = dyn(sd, act[t:t + 1], vel[t:t + 1], se_d)
                sd = dyn.sample(qm, qs)
                se_d = nd
                ed, (em, es) = envm(senv, vel[t:t + 1], scan_in[t:t + 1], ee_d)
                senv = envm.sample(em, es)
                ee_d = ed
        senv, sd, ee_d, se_d = (senv.detach(), sd.detach(),
                                 ee_d.detach(), se_d.detach())
        rs, vs, vl = [], [], []
        for t in range(H):
            a = actor.sample(torch.cat([senv, sd], -1))
            nd, (pm, ps) = dyn.prior(sd, a, se_d)
            sd = pm + ps * torch.randn_like(ps)
            se_d = nd
            x_hat = dyn_dec(sd)
            ed, (em, es) = envm.prior(senv, x_hat, ee_d)
            senv = em + es * torch.randn_like(es)
            ee_d = ed
            st = torch.cat([senv, sd], -1)
            if optimism > 0:
                outs = rew_ens.per_head(st)
                r_pred = outs.mean(0) + optimism * outs.std(0)
            else:
                r_pred = rew_ens.mean(st)
            rs.append(r_pred.clamp(r_lo, r_hi))
            vl.append(value.logits(st))
            vs.append(value(st))
        with torch.no_grad():
            v_boot = value_target(torch.cat([senv, sd], -1))
        R = [None] * (H + 1)
        G = v_boot
        rs_t, vs_t = torch.stack(rs), torch.stack(vs)
        vs_d = vs_t.detach()
        for t in reversed(range(H)):
            G = rs_t[t] + gamma * (lam * G + (1 - lam) * vs_d[t])
            R[t] = G
        returns = torch.stack(R[:H])
        vl_t = torch.stack(vl)
        v_loss = ce_twohot(vl_t, returns.detach())
        a_loss = -returns.mean()
        if bc_anchor > 0 and bc_cache is not None:
            bc_L, bc_A = bc_cache
            bidx = torch.randint(0, bc_L.shape[0], (64,), device=device)
            a_loss = a_loss + bc_anchor * F.mse_loss(
                actor.mu(bc_L[bidx]), bc_A[bidx])
        opt_v.zero_grad(); opt_a.zero_grad()
        (v_loss + a_loss).backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt_v.step(); opt_a.step()
        for p, pt in zip(value.parameters(), value_target.parameters()):
            pt.mul_(polyak).add_(p.detach(), alpha=1 - polyak)
        curve.append(float(scaler.decode(returns.mean())))
        enc_curve.append(float(returns.mean()))
        if epoch % log_every == 0:
            print(f'[dream] ep {epoch:5d} imag return enc '
                  f'{float(returns.mean()):+.3f} dec '
                  f'{np.mean(curve[-50:]):8.2f} '
                  f'(enc50 {np.mean(enc_curve[-50:]):+.3f})', flush=True)
    return curve, enc_curve


# ------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='dual_rssm.pt world model')
    ap.add_argument('--warm', default='',
                    help='dreamer_online_v2.pt to warm-start from')
    ap.add_argument('--data', nargs='+', required=True,
                    help='one or more dataset npz files')
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--finetune-epochs', type=int, default=250)
    ap.add_argument('--dream-epochs', type=int, default=25000)
    ap.add_argument('--horizon', type=int, default=15,
                    help='imagination horizon H (paper uses 15)')
    ap.add_argument('--polyak', type=float, default=0.98,
                    help='EMA coefficient of the slow target critic')
    ap.add_argument('--rew-min-ret', type=float, default=None,
                    help='if set, the REWARD head trains only on episodes '
                         'with total return >= this (env RSSM still trains '
                         'on all episodes)')
    ap.add_argument('--optimism', type=float, default=0.0,
                    help='dream-phase reward = mean + k * ensemble std')
    ap.add_argument('--bc-init', type=int, default=0,
                    help='if >0, behavior-clone the actor on expert episodes '
                         'for this many epochs before round 0')
    ap.add_argument('--bc-min-ret', type=float, default=-500.0,
                    help='episodes with return >= this are BC demonstrations')
    ap.add_argument('--bc-anchor', type=float, default=0.0,
                    help='during dreaming, add this weight x BC loss on '
                         'expert latents to the actor objective (leash '
                         'against drift/exploitation; needs --bc-init)')
    ap.add_argument('--seed', type=int, default=0,
                    help='torch/numpy seed (BC sampling etc.)')
    ap.add_argument('--bc-dagger', default='',
                    help='npz with state-level DAgger labels (lat, act_label);'
                         ' BC trains on it directly instead of episodes')
    # ---- ablation flags (for Table 2 in the paper) ----
    ap.add_argument('--ens-size', type=int, default=5,
                    help='reward ensemble size (1 = single head ablation)')
    ap.add_argument('--unfreeze-dyn', action='store_true',
                    help='also fine-tune the dynamics RSSM during dreaming '
                         '(ablation: no frozen dynamics)')
    ap.add_argument('--no-bc-init', action='store_true',
                    help='skip BC warm-start entirely (ablation)')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--actor-lr', type=float, default=1e-4)
    ap.add_argument('--seed-min-ret', type=float, default=-500.0,
                    help='episodes with total return >= this are dream seeds '
                         '(fine_tune still trains the world model on ALL '
                         'episodes); falls back to top-10 by return')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', required=True, help='run output dir')
    args = ap.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    print(f'device: {device}  out: {args.out}', flush=True)
    if device.type == 'cuda':
        print(f'gpu: {torch.cuda.get_device_name(0)}', flush=True)

    dyn, dyn_dec, envm, env_dec, _unused = load_frozen(args.ckpt, device)
    for m in (envm, env_dec):
        for p in m.parameters():
            p.requires_grad_(True)
    if args.unfreeze_dyn:
        # ablation: also fine-tune dynamics RSSM during dreaming
        for m in (dyn, dyn_dec):
            for p in m.parameters():
                p.requires_grad_(True)
        print('[ablation] dynamics RSSM UNFROZEN', flush=True)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size']
    lat = envm.stoch + dyn.stoch

    rew_ens = RewardEnsemble(lat, n=args.ens_size).to(device)
    actor = StochasticActor(lat, ck['act_size']).to(device)
    value = Value(lat).to(device)
    value_target = Value(lat).to(device)
    value_target.load_state_dict(value.state_dict())
    for p in value_target.parameters():
        p.requires_grad_(False)
    scaler = ReturnScaler()

    if args.warm and os.path.exists(args.warm):
        w = torch.load(args.warm, map_location=device, weights_only=False)
        actor.load_state_dict(w['actor'])
        value.load_state_dict(w['value'])
        value_target.load_state_dict(w['value'])
        try:
            envm.load_state_dict(w['envm'])
        except RuntimeError:
            # obs-dim change (e.g. added concentration channel): keep the
            # new world model's envm, warm-start only the actor/value heads
            print('warm envm shape mismatch -> keeping new WM envm '
                  '(actor/value still warm-started)', flush=True)
        rew_ens.load_state_dict(w['rew_ens'])
        scaler.scale = float(w['scaler'])
        print(f'warm-started from {args.warm} (scaler {scaler.scale:.1f})',
              flush=True)
    else:
        print('cold start (no warm checkpoint)', flush=True)

    # all datasets -> episode sequences
    seqs, rets = [], []
    for path in args.data:
        d = np.load(path)
        obs_all = torch.tensor(d['obs'], dtype=torch.float32, device=device)
        act_all = torch.tensor(d['actions'], dtype=torch.float32, device=device)
        vel_all = torch.tensor(d['vel'], dtype=torch.float32, device=device)
        rew_all = torch.tensor(d['rewards'], dtype=torch.float32, device=device)
        n0 = len(seqs)
        for e in np.unique(d['episode']):
            idx = np.where(d['episode'] == e)[0]
            if len(idx) > 60:
                seqs.append((obs_all[idx][1:], act_all[idx], vel_all[idx],
                             rew_all[idx]))
                rets.append(float(rew_all[idx].sum()))
        print(f'{path}: +{len(seqs) - n0} episodes', flush=True)
    scaler.update(np.asarray(rets))
    print(f'total: {len(seqs)} episodes, returns '
          f'[{min(rets):.0f}, {max(rets):.0f}], scaler {scaler.scale:.1f}',
          flush=True)

    # dream seeding hygiene: the actor imagines only from episodes that are
    # not far off-front (>= seed-min-ret total return); fine_tune still
    # trains the world model on ALL episodes
    order = np.argsort(rets)[::-1]
    seed_idx = [i for i in order if rets[i] >= args.seed_min_ret]
    if len(seed_idx) < 4:
        seed_idx = list(order[:10])
    dream_seqs = [seqs[i] for i in seed_idx]
    seed_rets = [rets[i] for i in seed_idx]
    print(f'dream seeds: {len(dream_seqs)}/{len(seqs)} episodes '
          f'(returns [{min(seed_rets):.0f}, {max(seed_rets):.0f}])',
          flush=True)

    # optional curated pool for the reward head
    rew_seqs = None
    if args.rew_min_ret is not None:
        rew_seqs = [seqs[i] for i, r in enumerate(rets)
                    if r >= args.rew_min_ret]
        print(f'reward-head pool: {len(rew_seqs)}/{len(seqs)} episodes '
              f'(returns >= {args.rew_min_ret:.0f})', flush=True)

    def save(name):
        torch.save({'actor': actor.state_dict(),
                    'value': value.state_dict(),
                    'envm': envm.state_dict(),
                    'rew_ens': rew_ens.state_dict(),
                    'scaler': scaler.scale},
                   f'{args.out}/{name}')

    # optional behavioral-cloning init: posterior-filter the demonstrations
    # once, cache latents, then regress tanh(mu(latent)) -> expert action
    bc_cache = None
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if (args.bc_init > 0 or args.bc_dagger) and not args.no_bc_init:
        tab_L, tab_A = [], []
        if args.bc_dagger:
            z = np.load(args.bc_dagger)
            tab_L.append(torch.tensor(z['lat'], dtype=torch.float32,
                                      device=device))
            tab_A.append(torch.tensor(z['act_label'], dtype=torch.float32,
                                      device=device))
            print(f'BC dagger table: {tab_L[-1].shape[0]} state labels from '
                  f'{args.bc_dagger}', flush=True)
        if args.bc_init > 0:
            bc_eps = [seqs[i] for i, r in enumerate(rets)
                      if r >= args.bc_min_ret]
            print(f'BC demos: {len(bc_eps)} episodes', flush=True)
            lats, acts = [], []
            with torch.no_grad():
                for e in bc_eps:
                    obs, act, vel = e[0], e[1], e[2]
                    scan_in = torch.cat(
                        [obs[:, vel_size:vel_size + scan_size], obs[:, -1:]], -1)
                    T = obs.shape[0]                     # obs is one shorter
                    se_d, sd = dyn.initial(1, device)
                    ee_d, senv = envm.initial(1, device)
                    prev_a = torch.zeros(1, act.shape[1], device=device)
                    for t in range(T):
                        # same alignment as eval-time filtering: latent_t is
                        # updated with the PREVIOUS action, target is act_t
                        nd, (qm, qs) = dyn(sd, prev_a, vel[t:t + 1], se_d)
                        sd = dyn.sample(qm, qs)
                        se_d = nd
                        ed, (em, es) = envm(senv, vel[t:t + 1],
                                            scan_in[t:t + 1], ee_d)
                        senv = envm.sample(em, es)
                        ee_d = ed
                        lats.append(torch.cat([senv, sd], -1)[0])
                        acts.append(act[t])
                        prev_a = act[t:t + 1]
            tab_L.append(torch.stack(lats))
            tab_A.append(torch.stack(acts))
        L = torch.cat(tab_L)
        A = torch.cat(tab_A)
        sat = float((A.abs() > 0.95).float().mean())
        print(f'[bc] demos {L.shape[0]} steps, |a|>0.95 fraction {sat:.2f}',
              flush=True)
        # atanh-target regression with a numerically-stable formula
        Ac = A.clamp(-0.999, 0.999)
        A_t = 0.5 * (torch.log1p(Ac) - torch.log1p(-Ac))
        opt_bc = torch.optim.Adam(actor.parameters(), lr=1e-3)
        for epoch in range(args.bc_init):
            idx = torch.randint(0, L.shape[0], (256,), device=device)
            loss = F.mse_loss(actor.mu(L[idx]), A_t[idx])
            opt_bc.zero_grad()
            loss.backward()
            opt_bc.step()
            if epoch % max(1, args.bc_init // 4) == 0:
                print(f'[bc] ep {epoch:5d} mse(atanh) {float(loss):.5f}',
                      flush=True)
        with torch.no_grad():
            idx = torch.randint(0, L.shape[0], (2048,), device=device)
            mse_a = F.mse_loss(torch.tanh(actor.mu(L[idx])), A[idx])
            print(f'[bc] final action-space mse {float(mse_a):.5f}',
                  flush=True)
        bc_cache = (L, A_t)
        save('bc_init.pt')

    best = -1e9
    all_curves = []
    t_start = time.time()
    for r in range(args.rounds):
        print(f'===== round {r} =====', flush=True)
        fine_tune(dyn, envm, env_dec, rew_ens, seqs, vel_size, scan_size,
                  device, scaler, args.finetune_epochs, rew_seqs=rew_seqs,
                  batch=args.batch)
        curve, enc_curve = behavior_learning(
            actor, value, value_target, dyn, dyn_dec, envm, rew_ens,
            dream_seqs, device, vel_size, scan_size, scaler,
            args.dream_epochs, H=args.horizon, polyak=args.polyak,
            actor_lr=args.actor_lr, optimism=args.optimism,
            bc_anchor=args.bc_anchor, bc_cache=bc_cache)
        all_curves.append(curve)
        tail = float(np.mean(curve[-200:]))
        enc_tail = float(np.mean(enc_curve[-200:]))
        print(f'[round {r}] dream mean decoded (last200) {tail:.2f} '
              f'enc {enc_tail:+.3f} '
              f'({(time.time() - t_start) / 60:.1f} min elapsed)', flush=True)
        save(f'round_{r}.pt')
        if enc_tail > best:
            best = enc_tail
            save('dreamer_server_best.pt')
        np.save(f'{args.out}/curves.npy', np.asarray(all_curves,
                                                     dtype=object),
                allow_pickle=True)
        np.save(f'{args.out}/enc_curves.npy',
                np.asarray([np.mean(c[-200:]) for c in all_curves]))
    save('dreamer_server.pt')
    print(f'DREAMER_SERVER_DONE best_imag_enc {best:+.3f}', flush=True)


if __name__ == '__main__':
    main()
