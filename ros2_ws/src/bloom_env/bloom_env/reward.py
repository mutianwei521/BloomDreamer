# -*- coding: utf-8 -*-
"""reward.py — paper-style reward with the shore replaced by the bloom front.

Reference (richard22b, Appendix B), shore-following task:
    R  = 1.0 * Rv + 2.5 * Rd
    Rd = max(-20, 1 - 0.5 * (dt - d)^2)          d: distance to shore
    Rv = 1 - |vt - v| / vt   if v >= 0.05 else -0.625
    (vt = 1.0 m/s, dt = 10 m in the paper)

Bloom adaptation (per the 7-step plan): d becomes the distance to the target
concentration isoline ("virtual shoreline"). Tracking ON the front means the
target distance is 0; d_scale normalizes the quadratic so the penalty grows
on a human-sensible length scale (paper used raw meters with dt=10).
Collision penalty terminates the episode (contacts topic, real physics).
"""

import numpy as np


def reward_step(u_fwd: float, d_front: float, *,
                vt: float = 1.0,
                target_d: float = 0.0,
                d_scale: float = 2.0,
                v_min: float = 0.05,
                backward_pen: float = -0.625,
                rd_floor: float = -20.0) -> dict:
    """One reward evaluation.

    u_fwd:   forward velocity in the body frame (m/s), odometry estimate
    d_front: signed distance to the front isoline (m); sign tells which side
             (positive = inside the bloom, negative = clean water side)
    Returns a dict with components (for logging) and the total 'reward'.
    """
    dev = (d_front - target_d) / max(d_scale, 1e-6)
    rd = max(rd_floor, 1.0 - 0.5 * dev * dev)
    if u_fwd >= v_min:
        rv = 1.0 - abs(vt - u_fwd) / vt
    else:
        rv = backward_pen
    return {
        'reward': 1.0 * rv + 2.5 * rd,
        'rv': rv,
        'rd': rd,
        'd_front': d_front,
        'u_fwd': u_fwd,
    }


def reward_collision(base: float = 0.0,
                     penalty: float = -10.0) -> float:
    """Collision/grounding event reward (episode terminates)."""
    return base + penalty
