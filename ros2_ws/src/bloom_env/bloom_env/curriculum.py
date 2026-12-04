# -*- coding: utf-8 -*-
"""curriculum.py — progressive spawn sampling (richard22b Appendix D.5).

The Gaussian pdf f(x) with mean mu (0 -> 1 over training) and sigma=0.25
draws the normalized difficulty d, eps in [0, 1]; the spawn point is offset
from the ideal trajectory (here: ON the front, heading = front tangent) by

    normal offset  = d   * max_distance     (paper: +-4 m)
    heading offset = arctan2(-d, 5) + eps * max_angle   (paper: +-3pi/4)

so early episodes start glued to the front pointing along it, later ones
start displaced to either side and must turn back.
"""

import numpy as np


class Curriculum:
    def __init__(self, total_steps: int = 1_000_000,
                 sigma: float = 0.25,
                 max_distance: float = 4.0,
                 max_angle: float = 3 * np.pi / 4):
        self.total_steps = max(total_steps, 1)
        self.sigma = sigma
        self.max_distance = max_distance
        self.max_angle = max_angle
        self.steps = 0

    @property
    def mu(self) -> float:
        return min(1.0, self.steps / self.total_steps)

    def sample(self, rng: np.random.Generator) -> dict:
        """Draw one spawn perturbation; call once per episode."""
        mu = self.mu

        def f_draw():
            # inverse-transform sample from the (unnormalized) Gaussian bump
            while True:
                x = rng.uniform(-0.5, 1.5)
                p = np.exp(-(x - mu) ** 2 / (2 * self.sigma ** 2))
                if rng.uniform() < p:
                    return x

        d = f_draw()          # ~ N(mu, sigma) truncated loosely to [0,1]-ish
        eps = f_draw()
        normal_off = d * self.max_distance
        heading_off = np.arctan2(-d, 5.0) + eps * self.max_angle
        self.steps += 1
        return {
            'd': d, 'eps': eps, 'mu': mu,
            'normal_offset_m': normal_off,
            'heading_offset_rad': heading_off,
        }
