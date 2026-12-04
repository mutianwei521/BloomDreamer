#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sac_baseline.py — P2: Standard SAC (Soft Actor-Critic) baseline.
Model-free RL trained on the same expert demonstration data as the
world-model approach. Uses MLP actor/critic (no world model, no
imagination). This provides a fair comparison: same data, same task,
different paradigm (model-free vs model-based).
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN = -20
LOG_STD_MAX = 2


class SACActor(nn.Module):
    """MLP actor with tanh-Gaussian output (no world model)"""
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def sample(self, obs, deterministic=False):
        mu, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        dist = Normal(mu, std)
        x = dist.rsample()  # reparameterization
        action = torch.tanh(x)
        log_prob = dist.log_prob(x).sum(-1) - torch.log(1 - action.pow(2) + 1e-6).sum(-1)
        return action, log_prob.unsqueeze(-1)


class SACCritic(nn.Module):
    """Twin Q-networks"""
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, obs, act):
        sa = torch.cat([obs, act], -1)
        return self.q1(sa), self.q2(sa)


class SAC:
    def __init__(self, obs_dim, act_dim, lr=3e-4, alpha=0.2,
                 tau=0.005, gamma=0.99, device='cuda'):
        self.actor = SACActor(obs_dim, act_dim).to(device)
        self.critic = SACCritic(obs_dim, act_dim).to(device)
        self.critic_target = SACCritic(obs_dim, act_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.log_alpha = torch.tensor(np.log(alpha), device=device,
                                       requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -act_dim
        self.tau = tau
        self.gamma = gamma
        self.device = device

    def update(self, batch):
        obs, act, rew, next_obs, done = batch
        obs = torch.as_tensor(obs, device=self.device)
        act = torch.as_tensor(act, device=self.device)
        rew = torch.as_tensor(rew, device=self.device).unsqueeze(-1)
        next_obs = torch.as_tensor(next_obs, device=self.device)
        done = torch.as_tensor(done, device=self.device).unsqueeze(-1)

        # critic update
        with torch.no_grad():
            next_act, next_logp = self.actor.sample(next_obs)
            q1_t, q2_t = self.critic_target(next_obs, next_act)
            q_t = torch.min(q1_t, q2_t) - self.log_alpha.exp() * next_logp
            target = rew + self.gamma * (1 - done) * q_t

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # actor update
        new_act, logp = self.actor.sample(obs)
        q1_new, q2_new = self.critic(obs, new_act)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.log_alpha.exp() * logp - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # temperature update
        alpha_loss = -(self.log_alpha *
                       (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # soft update target
        for p, pt in zip(self.critic.parameters(),
                         self.critic_target.parameters()):
            pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

        return {'critic_loss': float(critic_loss),
                'actor_loss': float(actor_loss)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/mnt/ssd4tb/usv_dreamer/data/datasetT.npz')
    ap.add_argument('--epochs', type=int, default=100000)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='sac_actor.pt')
    args = ap.parse_args()

    device = args.device
    d = np.load(args.data)
    obs = d['obs'].astype(np.float32)
    act = d['actions'].astype(np.float32)
    rew = d['rewards'].astype(np.float32)
    ep = d['episode']

    obs_dim = obs.shape[1]
    act_dim = act.shape[1]
    N = len(act)  # transitions, not observations
    print(f'data: {N} transitions, obs {obs_dim}, act {act_dim}')

    sac = SAC(obs_dim, act_dim, device=device)

    # build next_obs and done arrays
    next_obs = np.zeros((N, obs.shape[1]), dtype=obs.dtype)
    done = np.zeros(N, dtype=np.float32)
    for e in np.unique(ep):
        idx = np.where(ep == e)[0]
        for j in range(len(idx) - 1):
            next_obs[idx[j]] = obs[idx[j + 1]]
        next_obs[idx[-1]] = obs[idx[-1]]
        done[idx[-1]] = 1.0

    rng = np.random.default_rng(42)
    for epoch in range(args.epochs):
        idx = rng.integers(0, N, args.batch_size)
        batch = (obs[idx], act[idx], rew[idx], next_obs[idx], done[idx])
        losses = sac.update(batch)

        if epoch % 10000 == 0:
            print(f'epoch {epoch}: critic {losses["critic_loss"]:.4f} '
                  f'actor {losses["actor_loss"]:.4f} '
                  f'alpha {sac.log_alpha.exp().item():.3f}', flush=True)

    # save actor with the same format as dreamer checkpoints
    torch.save({
        'actor': sac.actor.state_dict(),
    }, args.out)
    print(f'saved {args.out}', flush=True)
    print('SAC_DONE', flush=True)


if __name__ == '__main__':
    main()
