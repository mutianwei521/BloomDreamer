#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tost_check.py - READ ONLY. Equivalence test (two one-sided tests) for the
pooled deployed system (40 missions) against the privileged expert
(20 missions), margin +-15 percentage points, Welch and Student variants,
plus the Mann-Whitney test for the 4,800-step comparison quoted nearby."""
import os
import numpy as np
from scipy import stats
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

R = r'D:\USV具身20261013\bloom_env_out\results_final'


def enc(name):
    z = np.load(os.path.join(R, name))
    fx, fy = z['fx'], z['fy']
    X, Y = np.meshgrid(fx, fy)
    out, i = [], 0
    while f'ep{i}' in z.files:
        e, f = z[f'ep{i}'], z.get(f'f{i}')
        x, y = e[:, 0].astype(np.float64), e[:, 1].astype(np.float64)
        if f is None:
            out.append(0.0); i += 1; continue
        pts = np.stack([x, y], 1)
        cx, cy = x.mean(), y.mean()
        near = ((np.hypot(X - cx, Y - cy) < 90.0) & (f >= 0.5) & ~np.isnan(f))
        if near.sum() < 5 or len(np.unique(pts.round(3), axis=0)) < 3:
            out.append(0.0)
        else:
            hull = ConvexHull(pts)
            out.append(float(MplPath(pts[hull.vertices]).contains_points(np.stack([X[near], Y[near]], 1)).mean()))
        i += 1
    return np.array(out)


pool = np.concatenate([enc('stat_hier_v4.npz'), enc('stat_champJ_v4_20.npz')]) * 100
exp = enc('stat20_expert.npz') * 100
d = pool.mean() - exp.mean()
va, vb = pool.var(ddof=1), exp.var(ddof=1)
na, nb = len(pool), len(exp)

# Welch
se_w = np.sqrt(va / na + vb / nb)
df_w = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
p_w = max(1 - stats.t.cdf((d + 15) / se_w, df_w), stats.t.cdf((d - 15) / se_w, df_w))
ci90_w = (d - stats.t.ppf(0.95, df_w) * se_w, d + stats.t.ppf(0.95, df_w) * se_w)

# Student
sp2 = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
se_s = np.sqrt(sp2 * (1 / na + 1 / nb))
df_s = na + nb - 2
p_s = max(1 - stats.t.cdf((d + 15) / se_s, df_s), stats.t.cdf((d - 15) / se_s, df_s))
ci90_s = (d - stats.t.ppf(0.95, df_s) * se_s, d + stats.t.ppf(0.95, df_s) * se_s)

print('pooled system: n=%d mean %.2f SD %.2f | expert: n=%d mean %.2f SD %.2f | diff %.2f'
      % (na, pool.mean(), pool.std(ddof=1), nb, exp.mean(), exp.std(ddof=1), d))
print('Welch   : SE %.3f df %.1f  TOST p = %.4f  90%% CI [%.1f, %.1f]' % (se_w, df_w, p_w, ci90_w[0], ci90_w[1]))
print('Student : SE %.3f df %.0f  TOST p = %.4f  90%% CI [%.1f, %.1f]' % (se_s, df_s, p_s, ci90_s[0], ci90_s[1]))

# 4,800-step comparison (system + progression vs expert), for reference only
p48 = enc('stat_4800_prog.npz') * 100
e48 = enc('stat_4800_expert.npz') * 100
u, p = stats.mannwhitneyu(p48, e48, alternative='two-sided')
print('4800 steps: system %.1f vs expert %.1f, Mann-Whitney p = %.2f' % (p48.mean(), e48.mean(), p))
ens = enc('stat_4800_ens.npz') * 100
u, p = stats.mannwhitneyu(ens, e48, alternative='two-sided')
print('4800 steps: ensemble %.1f vs expert %.1f, Mann-Whitney p = %.2f' % (ens.mean(), e48.mean(), p))
print('success Fisher 19/20 vs 18/20: p = %.2f' % stats.fisher_exact([[19, 1], [18, 2]])[1])
