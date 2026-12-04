#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_dual_rssm.py — step 5: decoupled world-model training (GPU).

Implements the Dual-RSSM split of "Learning Behaviors through Physics-driven
Latent Imagination" (richard22a) on the bloom-front dataset:

  Dynamics RSSM  p(S_dyn_t | S_dyn_{t-1}, a_{t-1}, x_t)
      - inputs: thruster actions a and proprioceptive velocities x
      - decoder reconstructs x_hat (velocity); loss = MSE + beta*KL
      - after training: frozen (the paper's "virtual dynamics engine")

  Environment RSSM  p(S_env_t | S_env_{t-1}, x_{t-1}, o_t)
      - inputs: front-scan observations o and velocities x
      - decoders reconstruct o_hat and predict the reward r
      - loss = MSE(o) + MSE(r) + beta*KL

Data: npz from bloom_env/collect_dataset.py (obs, actions, vel, rewards,
episode). Sequences are sampled per episode, batched to GPU.
usage: python3 train_dual_rssm.py --data /root/dual_rssm_data/dataset.npz \
          --epochs 200 --device cuda
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- models


class RSSM(nn.Module):
    """continuous RSSM (dreamerv2-style): GRU deter state + gaussian stoch"""

    def __init__(self, obs_size, act_size, deter=200, stoch=30, hidden=200,
                 min_std=0.1):
        super().__init__()
        self.deter, self.stoch, self.min_std = deter, stoch, min_std
        self.act_size = act_size
        self.inp = stoch + act_size       # prior input: prev stoch + action
        self.gru = nn.GRUCell(self.inp, deter)
        self.prior_m = nn.Linear(deter, stoch)
        self.prior_s = nn.Linear(deter, stoch)
        self.post_m = nn.Linear(deter + obs_size, stoch)
        self.post_s = nn.Linear(deter + obs_size, stoch)

    def initial(self, n, device):
        return (torch.zeros(n, self.deter, device=device),
                torch.zeros(n, self.stoch, device=device))

    def forward(self, prev_stoch, prev_act, obs, prev_deter):
        x = torch.cat([prev_stoch, prev_act], -1)
        deter = self.gru(x, prev_deter)
        stats = self._stats(torch.cat([deter, obs], -1), post=True)
        return deter, stats

    def prior(self, prev_stoch, prev_act, prev_deter):
        x = torch.cat([prev_stoch, prev_act], -1)
        deter = self.gru(x, prev_deter)
        return deter, self._stats(deter, post=False)

    def _stats(self, x, post):
        m = self.post_m if post else self.prior_m
        s = self.post_s if post else self.prior_s
        mean = m(x)
        std = F.softplus(s(x)) + self.min_std
        return mean, std

    @staticmethod
    def sample(mean, std):
        return mean + std * torch.randn_like(mean)


def kl_normal(qm, qs, pm, ps):
    """analytic KL between diagonal gaussians, summed over stoch dim"""
    var_q, var_p = qs.pow(2), ps.pow(2)
    return 0.5 * ((2 * torch.log(ps / qs)) + (var_q + (qm - pm).pow(2)) / var_p
                  - 1).sum(-1)


def mlp(sizes, act=nn.ELU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


# ---------------------------------------------------------------- training

def load_sequences(path, seq_len, device):
    d = np.load(path)
    obs = torch.tensor(d['obs'], dtype=torch.float32, device=device)
    act = torch.tensor(d['actions'], dtype=torch.float32, device=device)
    vel = torch.tensor(d['vel'], dtype=torch.float32, device=device)
    rew = torch.tensor(d['rewards'], dtype=torch.float32, device=device)
    ep = d['episode']
    # split into episodes -> (obs_post, act, vel, rew); obs has T+1 entries
    # per episode (reset obs first), so obs[1:] aligns with action/reward
    seqs = []
    for e in np.unique(ep):
        idx = np.where(ep == e)[0]
        if len(idx) >= 2 * seq_len + 2:
            seqs.append((obs[idx][1:], act[idx], vel[idx], rew[idx]))
    return seqs


def train_rssm(name, rssm, decoder, inputs, targets, seq_len, batch_size,
               epochs, device, lr=3e-4, beta=1.0, tag=''):
    """generic sequence training: inputs=(prior_inp_t, obs_t), targets=y_t"""
    opt = torch.optim.Adam(
        list(rssm.parameters()) + list(decoder.parameters()), lr=lr)
    n_seq = len(inputs)
    losses = []
    for epoch in range(epochs):
        tot_mse, tot_kl, count = 0.0, 0.0, 0
        for _ in range(max(1, n_seq // batch_size)):
            batch_idx = np.random.choice(n_seq, size=min(batch_size, n_seq),
                                         replace=False)
            batch = [inputs[i] for i in batch_idx]
            b = len(batch)
            t0 = np.random.randint(0, min(len(batch[0][0]) - seq_len - 1, 64) + 1)
            prior_inp = torch.stack([x[0][t0:t0 + seq_len] for x in batch])
            obs_seq = torch.stack([x[1][t0:t0 + seq_len] for x in batch])
            tgt = torch.stack([y[t0:t0 + seq_len] for y in
                               [targets[i] for i in batch_idx]])
            deter, stoch = rssm.initial(b, device)
            mses, kls = [], []
            for t in range(seq_len):
                nd, (pm, ps) = rssm.prior(stoch, prior_inp[:, t], deter)
                _, (qm, qs) = rssm(stoch, prior_inp[:, t], obs_seq[:, t], deter)
                samp = rssm.sample(qm, qs)
                mses.append(((decoder(samp) - tgt[:, t]) ** 2).mean(-1))
                kls.append(kl_normal(qm, qs, pm, ps))
                deter, stoch = nd, samp
            loss = (torch.stack(mses).mean(0).mean()
                    + beta * torch.stack(kls).mean(0).mean())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(rssm.parameters()) + list(decoder.parameters()), 100.0)
            opt.step()
            tot_mse += float(torch.stack(mses).mean())
            tot_kl += float(torch.stack(kls).mean())
            count += 1
        losses.append((tot_mse / max(count, 1), tot_kl / max(count, 1)))
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            m, k = losses[-1]
            print(f'[{name}] epoch {epoch:4d}  mse {m:.5f}  kl {k:.3f}',
                  flush=True)
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/root/dual_rssm_data/dataset.npz')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--seq-len', type=int, default=32)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--beta', type=float, default=1.0)
    ap.add_argument('--device',
                    default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default='/root/dual_rssm_data')
    args = ap.parse_args()

    print(f'device: {args.device}')
    if args.device == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')
    device = torch.device(args.device)

    seqs = load_sequences(args.data, args.seq_len, device)
    print(f'{len(seqs)} episodes, obs dim {seqs[0][0].shape[-1]}, '
          f'act dim {seqs[0][1].shape[-1]}')
    obs_size = seqs[0][0].shape[-1]
    act_size = seqs[0][1].shape[-1]
    vel_size = seqs[0][2].shape[-1]

    # split observation into front scan + proprio, per the decoupled design
    scan_size = obs_size - vel_size - 1        # beams (+signed d at the end)

    # ---------------- Dynamics RSSM: (a, x) -> x_hat ----------------
    dyn = RSSM(vel_size, act_size).to(device)
    dyn_dec = mlp([dyn.stoch, 200, vel_size]).to(device)
    dyn_inputs = [(s[1], s[2]) for s in seqs]              # (actions, vel)
    dyn_targets = [s[2] for s in seqs]                     # reconstruct vel
    t0 = time.time()
    dyn_losses = train_rssm('dyn', dyn, dyn_dec, dyn_inputs, dyn_targets,
                            args.seq_len, args.batch, args.epochs, device,
                            beta=args.beta)
    print(f'dynamics rssm trained in {time.time() - t0:.0f}s -> freezing')
    for p in dyn.parameters():
        p.requires_grad_(False)

    # ---------------- Environment RSSM: (x, o_scan) -> o_hat + reward ----
    env = RSSM(scan_size + 1, vel_size).to(device)
    env_dec = mlp([env.stoch, 400, 300, scan_size + 1]).to(device)
    rew_dec = mlp([env.stoch + dyn.stoch, 200, 200, 1]).to(device)
    # observation for env model: scan part + signed deviation (last column)
    obs_env = [torch.cat([s[0][:, vel_size:vel_size + scan_size],
                          s[0][:, -1:]], -1) for s in seqs]
    env_inputs = [(s[2], oe) for s, oe in zip(seqs, obs_env)]  # (vel, obs_env)
    t0 = time.time()
    env_losses = train_rssm('env', env, env_dec, env_inputs, obs_env,
                            args.seq_len, args.batch, args.epochs, device,
                            beta=args.beta)
    print(f'environment rssm trained in {time.time() - t0:.0f}s')

    # reward head on concatenated latents (uses frozen dynamics latents)
    print('training reward head ...')
    opt = torch.optim.Adam(rew_dec.parameters(), lr=3e-4)
    for epoch in range(args.epochs):
        idx = int(np.random.randint(len(seqs)))
        s, oe = seqs[idx], obs_env[idx]
        window = min(len(oe), 200)
        with torch.no_grad():
            deter_e, se = env.initial(1, device)
            deter_d, sd = dyn.initial(1, device)
            lats = []
            for t in range(window):
                deter_e, (qm, qs) = env(se, s[2][t:t + 1], oe[t:t + 1], deter_e)
                se = env.sample(qm, qs)
                deter_d, (dm, ds) = dyn.prior(sd, s[1][t:t + 1], deter_d)
                sd = dyn.sample(dm, ds)
                lats.append(torch.cat([se, sd], -1))
            lat = torch.cat(lats, 0)                       # (window, lat)
        r_pred = rew_dec(lat).squeeze(-1)
        r_tgt = s[3][:window]
        loss = F.mse_loss(r_pred, r_tgt)
        opt.zero_grad(); loss.backward(); opt.step()
        if epoch % max(1, args.epochs // 5) == 0:
            print(f'[reward] epoch {epoch:4d}  mse {float(loss):.4f}',
                  flush=True)

    os.makedirs(args.out, exist_ok=True)
    torch.save({'dyn': dyn.state_dict(), 'dyn_dec': dyn_dec.state_dict(),
                'env': env.state_dict(), 'env_dec': env_dec.state_dict(),
                'rew_dec': rew_dec.state_dict(),
                'obs_size': obs_size, 'act_size': act_size,
                'vel_size': vel_size, 'scan_size': scan_size},
               os.path.join(args.out, 'dual_rssm.pt'))
    print(f'checkpoint saved: {os.path.join(args.out, "dual_rssm.pt")}')
    print('DUAL_RSSM_TRAINING_DONE')


if __name__ == '__main__':
    main()
