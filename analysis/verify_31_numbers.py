#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_31_numbers.py - READ ONLY.

Recomputes, from the archived evaluation files, every number quoted in
Section 3.1 of the manuscript (Tables 2 and 3 and the text around them),
plus the statistical tests. Writes a UTF-8 report."""
import io
import os
import numpy as np
from scipy import stats
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

R = r'D:\USV具身20261013\bloom_env_out\results_final'
OUT = r'D:\usv_staging\_v4_31\numbers_report.txt'


def analyse(name):
    z = np.load(os.path.join(R, name))
    fx, fy = z['fx'], z['fy']
    X, Y = np.meshgrid(fx, fy)
    encs, laps, paths, cols = [], [], [], None
    i = 0
    while f'ep{i}' in z.files:
        e, f = z[f'ep{i}'], z.get(f'f{i}')
        if cols is None:
            cols = e.shape[1]
        x, y = e[:, 0], e[:, 1]
        pts = np.stack([x, y], 1)
        if len(np.unique(pts.round(3), axis=0)) < 3:
            encs.append(0.0); laps.append(0.0); paths.append(0.0); i += 1; continue
        ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
        laps.append(abs(np.diff(ang).sum() / (2 * np.pi)))
        paths.append(float(np.hypot(np.diff(x), np.diff(y)).sum()))
        if f is None:
            encs.append(0.0); i += 1; continue
        cx, cy = x.mean(), y.mean()
        near = ((np.hypot(X - cx, Y - cy) < 90.0) & (f >= 0.5) & ~np.isnan(f))
        if near.sum() < 5:
            encs.append(0.0)
        else:
            hull = ConvexHull(pts)
            poly = MplPath(pts[hull.vertices])
            encs.append(float(poly.contains_points(np.stack([X[near], Y[near]], 1)).mean()))
        i += 1
    return dict(enc=np.array(encs), laps=np.array(laps), path=np.array(paths),
                cols=cols, n=i, raw=z)


def line(label, d):
    e = d['enc']
    return ('%-34s n=%2d  mean %.1f  SD(pop) %.1f  SD(n-1) %.1f  succ %2d  >=70%% %2d  zero %d | laps %.1f+-%.1f  path %.0f+-%.0f  ep_cols %s'
            % (label, d['n'], e.mean() * 100, e.std() * 100, e.std(ddof=1) * 100,
               int((e >= 0.5).sum()), int((e >= 0.7).sum()), int((e == 0).sum()),
               d['laps'].mean(), d['laps'].std(), d['path'].mean(), d['path'].std(), d['cols']))


D = {}
for key, fn in [('sysB', 'stat_hier_v4.npz'), ('sysJ', 'stat_champJ_v4_20.npz'),
                ('champB', 'stat20_champB.npz'), ('champJ', 'stat20_champJ.npz'),
                ('expert', 'stat20_expert.npz'), ('g17_20', 'stat20_gen17d.npz'),
                ('g17_20b', 'stat20b_gen17d.npz'), ('g17_40', 'stat40_gen17d.npz'),
                ('p4800', 'stat_4800_prog.npz'), ('e4800', 'stat_4800_expert.npz'),
                ('ens4800', 'stat_4800_ens.npz'), ('w600', 'stat_4800_wrap600.npz'),
                ('random', 'snap_random.npz')]:
    D[key] = analyse(fn)

L = []
L.append('=== containment, laps, path per archived file ===')
for k, d in D.items():
    L.append(line(k, d))
L.append('')
L.append('per-episode containment:')
for k, d in D.items():
    L.append('  %-9s %s' % (k, ' '.join('%.0f' % (v * 100) for v in d['enc'])))
L.append('')

# which columns of ep carry a usable per-step return?
L.append('=== ep array columns (first file) ===')
z = D['sysB']['raw']
e = z['ep0']
L.append('  shape %s' % (e.shape,))
for c in range(e.shape[1]):
    col = e[:, c]
    L.append('  col %d: first %s  last %s  nan %d  min %.3f max %.3f mean %.3f'
             % (c, np.round(col[:3], 3).tolist(), np.round(col[-3:], 3).tolist(),
                int(np.isnan(col).sum()), np.nanmin(col), np.nanmax(col), np.nanmean(col)))

# pooled system
pool = np.concatenate([D['sysB']['enc'], D['sysJ']['enc']])
g40 = D['g17_40']['enc']
g40b = np.concatenate([D['g17_20']['enc'], D['g17_20b']['enc']])
exp = D['expert']['enc']

L.append('')
L.append('=== statistics ===')
L.append('pooled system: n %d mean %.2f SD(pop) %.2f SD(n-1) %.2f succ %d'
         % (len(pool), pool.mean() * 100, pool.std() * 100, pool.std(ddof=1) * 100, int((pool >= 0.5).sum())))
L.append('gen17d n=40 file == 20+20 files: %s   mean %.2f SD %.2f succ %d'
         % (np.array_equal(g40, g40b, equal_nan=True) and len(g40) == 40, g40.mean() * 100, g40.std() * 100, int((g40 >= 0.5).sum())))


def fisher(a, na, b, nb, label):
    odds, p = stats.fisher_exact([[a, na - a], [b, nb - b]])
    L.append('  Fisher two-sided  %-44s %d/%d vs %d/%d  p = %.4f' % (label, a, na, b, nb, p))
    return p


def mw(a, b, label, seed=0):
    u, p = stats.mannwhitneyu(a, b, alternative='two-sided')
    rng = np.random.default_rng(seed)
    boots = np.array([(rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()) for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lo10, hi10 = np.percentile(boots, [5, 95])
    L.append('  Mann-Whitney      %-44s diff %+.1f pp  95%% CI [%+.1f, %+.1f]  p = %.3f'
             % (label, (a.mean() - b.mean()) * 100, lo * 100, hi * 100, p))
    return p


fisher(16, 20, 19, 40, 'champB system 16/20 vs gen17d 19/40')
fisher(14, 20, 19, 40, 'champB raw 14/20 vs gen17d 19/40')
fisher(33, 40, 19, 40, 'pooled system 33/40 vs gen17d 19/40')
fisher(33, 40, 17, 20, 'pooled system 33/40 vs expert 17/20')
fisher(16, 20, 17, 20, 'champB system 16/20 vs expert 17/20')
mw(D['sysB']['enc'], g40, 'champB system vs gen17d')
mw(pool, g40, 'pooled system vs gen17d')
mw(D['sysB']['enc'], exp, 'champB system vs expert')
mw(pool, exp, 'pooled system vs expert')
for s in range(1, 6):
    mw(pool, exp, 'pooled system vs expert (seed %d)' % s, seed=s)

# TOST, Welch, margin +-15 percentage points
def tost(a, b, margin, label):
    d = (a.mean() - b.mean()) * 100
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) * 100
    df = (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** 2 / (
        (a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1) + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
    t_low = (d + margin) / se          # H0: diff <= -margin
    t_high = (d - margin) / se         # H0: diff >= +margin
    p_low = 1 - stats.t.cdf(t_low, df)
    p_high = stats.t.cdf(t_high, df)
    tcrit = stats.t.ppf(0.95, df)
    L.append('  TOST Welch %-34s diff %+.2f pp  SE %.2f  df %.1f  p(lower) %.2g  p(upper) %.2g  p_tost %.2g  90%% CI [%+.1f, %+.1f]'
             % (label, d, se, df, p_low, p_high, max(p_low, p_high), d - tcrit * se, d + tcrit * se))


L.append('')
L.append('=== equivalence (two one-sided tests, margin +-15 pp) ===')
tost(pool, exp, 15, 'pooled system vs expert')
tost(D['sysB']['enc'], exp, 15, 'champB system vs expert')

# expert laps at 4800 steps
L.append('')
L.append('=== laps ===')
for k in ['expert', 'e4800', 'champB', 'sysB', 'champJ', 'sysJ', 'p4800', 'ens4800', 'w600', 'random']:
    L.append('  %-9s laps mean %.2f SD %.2f  per-ep %s' % (k, D[k]['laps'].mean(), D[k]['laps'].std(),
             ' '.join('%.1f' % v for v in D[k]['laps'])))
L.append('')
L.append('=== path (m) ===')
for k in ['random', 'champB', 'sysB', 'champJ', 'sysJ', 'expert', 'g17_40']:
    L.append('  %-9s path mean %.0f SD %.0f' % (k, D[k]['path'].mean(), D[k]['path'].std()))

io.open(OUT, 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
print('report written, %d lines' % len(L))
