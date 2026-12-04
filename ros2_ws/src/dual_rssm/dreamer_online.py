#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dreamer_online.py v2 — Physics-Driven Dreamer with DreamerV3 stabilizers.

On top of v1 (online interleaved collect->learn->dream, frozen dynamics,
KL-balanced fine-tune):
  + symlog-encoded reward/value targets with percentile return scaling
  + EMA slow-target critic for the lambda-return recursion
  + 5-head reward ensemble, mean prediction (anti pessimistic bias)
  + return-prioritized online replay pool (WSRL-inspired data hygiene)

usage: see scripts/run_dreamer_online.sh
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rclpy

from bloom_env.env import BloomFrontEnv

from train_dual_rssm import RSSM, mlp, kl_normal
from imagine import load_frozen


# ------------------------------------------------ DreamerV3 stabilizers

def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * torch.expm1(torch.abs(x))


# ---- two-hot discretization (DreamerV3) ----
N_BINS = 255
Z_MIN, Z_MAX = -8.0, 3.0           # realistic 15-step encoded return range


def _support(device):
    return torch.linspace(Z_MIN, Z_MAX, N_BINS, device=device)


def twohot(z):
    """encode scalar tensor z as a two-hot distribution over the bins"""
    pos = (z.clamp(Z_MIN, Z_MAX) - Z_MIN) / (Z_MAX - Z_MIN) * (N_BINS - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=N_BINS - 1)
    w = (pos - lo).unsqueeze(-1)
    out = torch.zeros(*z.shape, N_BINS, device=z.device)
    out.scatter_(-1, lo.unsqueeze(-1), (1.0 - w))
    out.scatter_add_(-1, hi.unsqueeze(-1), w)
    return out


def bins_expectation(logits):
    """differentiable scalar expectation from bin logits"""
    p = torch.softmax(logits, dim=-1)
    return (p * _support(logits.device)).sum(-1)


def ce_twohot(logits, target_z):
    tgt = twohot(target_z)
    return -(tgt * F.log_softmax(logits, dim=-1)).sum(-1).mean()


class ReturnScaler:
    """EMA of the 5-95 percentile range of SYMLOGGED returns; encoded
    rewards then live at ~unit scale (the DreamerV3 recipe)."""

    def __init__(self, init=10.0):
        self.scale = float(init)

    def update(self, returns):
        r = np.asarray(returns, dtype=np.float64)
        sl = np.sign(r) * np.log1p(np.abs(r))     # symlog domain
        lo, hi = np.percentile(sl, 5), np.percentile(sl, 95)
        rng = float(np.clip(hi - lo, 1.0, 50.0))
        self.scale = 0.9 * self.scale + 0.1 * rng

    def encode(self, r):
        return symlog(r) / self.scale

    def bounds_z(self):
        """encoded bounds of the physically possible per-step reward
        (rd floor -50, rv max +1, collision -10) — clamping the ensemble to
        this range kills latent-space extrapolation (model exploitation)"""
        with torch.no_grad():
            lo = float(self.encode(torch.tensor(-51.0)))
            hi = float(self.encode(torch.tensor(4.0)))
        return lo, hi

    def decode(self, z):
        # clamp in the RAW reward domain (physically [-51, +4]); clamping the
        # scaled symlog input instead saturates and wrecks the display
        return symexp(z * self.scale).clamp(-100.0, 50.0)


class RewardEnsemble(nn.Module):
    """N two-hot reward heads; prediction = mean of per-head expectations.
    Outputs are bounded by the bin support — no latent-space extrapolation."""

    def __init__(self, lat, n=5, hidden=200):
        super().__init__()
        self.heads = nn.ModuleList(
            [mlp([lat, hidden, hidden, N_BINS]) for _ in range(n)])

    def mean(self, s):
        return torch.stack(
            [bins_expectation(h(s)) for h in self.heads], 0).mean(0)

    def all_logits(self, s):
        return torch.stack([h(s) for h in self.heads], 0)

    def disagreement(self, s):
        outs = torch.stack(
            [bins_expectation(h(s)) for h in self.heads], 0)
        return outs.std(0).mean()


class StochasticActor(nn.Module):
    """tanh-Gaussian policy (reparameterized)"""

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
    """two-hot critic: forward() is the bounded scalar expectation;
    logits() feeds the cross-entropy loss against two-hot lambda-returns"""

    def __init__(self, lat, hidden=200):
        super().__init__()
        self.net = mlp([lat, hidden, hidden, N_BINS])

    def logits(self, s):
        return self.net(s)

    def forward(self, s):
        return bins_expectation(self.net(s))


# ------------------------------------------------ collection

def collect_episodes(env, actor, dyn, envm, device, vel_size, scan_size,
                     n_episodes, steps, rng, noise=0.25, deterministic=False):
    eps = []
    for ep in range(n_episodes):
        obs = env.reset()
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        vel_t = obs_t[:, :vel_size]
        scan_t = torch.cat([obs_t[:, vel_size:vel_size + scan_size],
                            obs_t[:, -1:]], -1)
        se_d, sd = dyn.initial(1, device)
        ee_d, senv = envm.initial(1, device)
        with torch.no_grad():
            se_d, (qm, qs) = dyn(sd, torch.zeros(1, 2, device=device), vel_t, se_d)
            sd = dyn.sample(qm, qs)
            ee_d, (em, es) = envm(senv, vel_t, scan_t, ee_d)
            senv = envm.sample(em, es)
        data = {'obs': [obs], 'actions': [], 'rewards': [], 'vel': []}
        ret, done, t = 0.0, False, 0
        while not done and t < steps:
            with torch.no_grad():
                a = actor.sample(torch.cat([senv, sd], -1),
                                 deterministic=deterministic)[0].cpu().numpy()
            a = np.clip(a + rng.normal(0, noise, 2), -1, 1)
            obs, r, done, trunc, info = env.step(a)
            ret += r
            t += 1
            data['actions'].append(a)
            data['rewards'].append(r)
            data['vel'].append(list(env._vel))
            data['obs'].append(obs)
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
        eps.append(({k: np.asarray(v, dtype=np.float32)
                     for k, v in data.items()}, ret))
        env.get_logger().info(
            f'[collect] ep {ep}: steps {t} return {ret:.1f}'
            + (' (greedy)' if deterministic else ''))
    return eps


def to_tensors(eps, device):
    out = []
    for e, ret in eps:
        obs = torch.tensor(e['obs'][1:], dtype=torch.float32, device=device)
        act = torch.tensor(e['actions'], dtype=torch.float32, device=device)
        vel = torch.tensor(e['vel'], dtype=torch.float32, device=device)
        rew = torch.tensor(e['rewards'], dtype=torch.float32, device=device)
        out.append((obs, act, vel, rew, ret))
    return out


# ------------------------------------------------ learning phases

def fine_tune(dyn, envm, env_dec, rew_ens, seqs, vel_size, scan_size,
              device, scaler, epochs, batch=16, seq_len=32, lr=3e-4):
    params = (list(envm.parameters()) + list(env_dec.parameters())
              + list(rew_ens.parameters()))
    opt = torch.optim.Adam(params, lr=lr)
    n = len(seqs)
    for epoch in range(epochs):
        idx = np.random.choice(n, size=min(batch, n), replace=False)
        batch_eps = [seqs[i] for i in idx]
        b = len(batch_eps)
        t0 = np.random.randint(0, 32)
        obs_b = torch.stack([e[0][t0:t0 + seq_len] for e in batch_eps])
        vel_b = torch.stack([e[2][t0:t0 + seq_len] for e in batch_eps])
        act_b = torch.stack([e[1][t0:t0 + seq_len] for e in batch_eps])
        rew_b = torch.stack([scaler.encode(e[3][t0:t0 + seq_len])
                             for e in batch_eps])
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
        deter, stoch = envm.initial(b, device)
        deter_d, sd = dyn.initial(b, device)
        r_loss = 0.0
        for t in range(seq_len):
            nd, (qm, qs) = envm(stoch, vel_b[:, t], scan_b[:, t], deter)
            stoch = envm.sample(qm, qs)
            deter = nd
            ndd, (dm, ds) = dyn.prior(sd, act_b[:, t], deter_d)
            sd = dyn.sample(dm, ds)
            deter_d = ndd
            logits_all = rew_ens.all_logits(torch.cat([stoch, sd], -1))
            tgt = twohot(rew_b[:, t])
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
                      polyak=0.98):
    # two-hot heads are bounded by their bin support — no clamps needed
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-4)
    opt_v = torch.optim.Adam(value.parameters(), lr=1e-3)
    rng = np.random.default_rng()
    curve = []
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
            rs.append(rew_ens.mean(st))          # bounded encoded reward
            vl.append(value.logits(st))          # critic logits for CE loss
            vs.append(value(st))
        # lambda-returns in the encoded space; slow target critic bootstrap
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
        opt_v.zero_grad(); opt_a.zero_grad()
        (v_loss + a_loss).backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt_v.step(); opt_a.step()
        for p, pt in zip(value.parameters(), value_target.parameters()):
            pt.mul_(polyak).add_(p.detach(), alpha=1 - polyak)
        curve.append(float(scaler.decode(returns.mean())))
        if epoch % max(1, epochs // 10) == 0:
            print(f'[dream] ep {epoch:5d} imag return enc '
                  f'{float(returns.mean()):+.3f} dec '
                  f'{np.mean(curve[-50:]):8.2f}', flush=True)
    return curve


# ------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/root/dual_rssm_data/dual_rssm.pt')
    ap.add_argument('--seed-data', default='/root/dual_rssm_data/dataset3.npz')
    ap.add_argument('--iterations', type=int, default=3)
    ap.add_argument('--episodes-per-iter', type=int, default=8)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--hz', type=float, default=12.0)
    ap.add_argument('--world', default='madine_train')
    ap.add_argument('--finetune-epochs', type=int, default=60)
    ap.add_argument('--dream-epochs', type=int, default=2000)
    ap.add_argument('--eval-episodes', type=int, default=3)
    ap.add_argument('--replay-keep-frac', type=float, default=0.7,
                    help='fraction of online episodes kept by return rank')
    ap.add_argument('--curriculum-end', type=float, default=0.6,
                    help='curriculum mu reached by the last iteration')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='/root/dual_rssm_data')
    args = ap.parse_args()

    device = torch.device(args.device)
    print(f'device: {device}', flush=True)
    dyn, dyn_dec, envm, env_dec, _unused = load_frozen(args.ckpt, device)
    for m in (envm, env_dec):
        for p in m.parameters():
            p.requires_grad_(True)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    vel_size, scan_size = ck['vel_size'], ck['scan_size']

    rew_ens = RewardEnsemble(envm.stoch + dyn.stoch, n=5).to(device)
    actor = StochasticActor(envm.stoch + dyn.stoch, ck['act_size']).to(device)
    value = Value(envm.stoch + dyn.stoch).to(device)
    value_target = Value(envm.stoch + dyn.stoch).to(device)
    value_target.load_state_dict(value.state_dict())
    for p in value_target.parameters():
        p.requires_grad_(False)
    scaler = ReturnScaler()

    # seed dataset (curated expert mix) — kept permanently
    d = np.load(args.seed_data)
    obs_all = torch.tensor(d['obs'], dtype=torch.float32, device=device)
    act_all = torch.tensor(d['actions'], dtype=torch.float32, device=device)
    vel_all = torch.tensor(d['vel'], dtype=torch.float32, device=device)
    rew_all = torch.tensor(d['rewards'], dtype=torch.float32, device=device)
    seed_seqs, seed_rets = [], []
    for e in np.unique(d['episode']):
        idx = np.where(d['episode'] == e)[0]
        if len(idx) > 60:
            seed_seqs.append((obs_all[idx][1:], act_all[idx], vel_all[idx],
                              rew_all[idx]))
            seed_rets.append(float(rew_all[idx].sum()))
    scaler.update(np.asarray(seed_rets))
    print(f'seed: {len(seed_seqs)} episodes, scaler {scaler.scale:.1f}',
          flush=True)

    rclpy.init()
    # curriculum ramps with the number of collected episodes: mu goes from 0
    # toward curriculum-end over the planned resets (paper appendix D.5)
    n_resets = args.iterations * args.episodes_per_iter
    total_curr = max(1, int(n_resets / max(args.curriculum_end, 0.05)))
    env = BloomFrontEnv(control_hz=args.hz, max_steps=args.steps,
                        world=args.world,
                        total_curriculum_steps=total_curr)
    print(f'curriculum: {n_resets} resets -> mu reaches ~'
          f'{min(1.0, n_resets / total_curr):.2f}', flush=True)
    rng = np.random.default_rng(11)

    online_pool = []          # (episode tensors, return) — replayed, trimmed
    curves = []
    for it in range(args.iterations):
        print(f'===== iteration {it} =====', flush=True)
        eps = collect_episodes(env, actor, dyn, envm, device, vel_size,
                               scan_size, args.episodes_per_iter, args.steps,
                               rng)
        online_pool.extend(to_tensors(eps, device))
        # WSRL-style hygiene: keep only the best episodes by return
        online_pool.sort(key=lambda x: x[4], reverse=True)
        keep = max(2, int(len(online_pool) * args.replay_keep_frac))
        dropped = len(online_pool) - keep
        online_pool = online_pool[:keep]
        rets_now = np.asarray([x[4] for x in online_pool]
                              + seed_rets)
        scaler.update(rets_now)
        print(f'[pool] kept {keep} online eps (dropped {dropped} worst); '
              f'best {rets_now.max():.0f}, scaler {scaler.scale:.1f}',
              flush=True)
        seqs = seed_seqs + [x[:4] for x in online_pool]
        fine_tune(dyn, envm, env_dec, rew_ens, seqs, vel_size, scan_size,
                  device, scaler, args.finetune_epochs)
        curve = behavior_learning(actor, value, value_target, dyn, dyn_dec,
                                  envm, rew_ens, seqs, device, vel_size,
                                  scan_size, scaler, args.dream_epochs)
        curves.append(curve)
        print(f'[iter {it}] dream mean decoded (last100) '
              f'{np.mean(curve[-100:]):.2f}', flush=True)

    eps = collect_episodes(env, actor, dyn, envm, device, vel_size,
                           scan_size, args.eval_episodes, args.steps, rng,
                           noise=0.0, deterministic=True)
    for i, (e, ret) in enumerate(eps):
        print(f'[EVAL] ep {i}: return {ret:.1f} over {len(e["rewards"])} steps',
              flush=True)
    torch.save({'actor': actor.state_dict(), 'value': value.state_dict(),
                'envm': envm.state_dict(), 'rew_ens': rew_ens.state_dict(),
                'scaler': scaler.scale},
               f'{args.out}/dreamer_online_v2.pt')
    np.save(f'{args.out}/online_curves_v2.npy', np.asarray(curves))
    print('DREAMER_ONLINE_V2_DONE', flush=True)
    env.close()
    env.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
