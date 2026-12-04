#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_path.py - READ ONLY. Tries to reproduce the path lengths printed in
Table 2 from the archived trajectories."""
import itertools
import os
import numpy as np

R = r'D:\USV具身20261013\bloom_env_out\results_final'


def paths(name, stop=None):
    z = np.load(os.path.join(R, name))
    out, i = [], 0
    while f'ep{i}' in z.files:
        e = z[f'ep{i}'][:stop]
        x, y = e[:, 0].astype(np.float64), e[:, 1].astype(np.float64)
        out.append(float(np.hypot(np.diff(x), np.diff(y)).sum()))
        i += 1
    return np.array(out)


def show(label, p):
    print('%-46s n=%2d  mean %6.1f  SD(pop) %5.1f  SD(n-1) %5.1f' % (label, len(p), p.mean(), p.std(), p.std(ddof=1)))


for fn in ['stat_hier_v4.npz', 'stat20_champB.npz', 'stat40_gen17d.npz', 'stat20_gen17d.npz', 'stat20b_gen17d.npz',
           'snap_random.npz', 'stat20_expert.npz', 'stat20_champJ.npz', 'stat_champJ_v4_20.npz']:
    p = paths(fn)
    show(fn, p)
    print('      per-episode: ' + ' '.join('%.0f' % v for v in p))

print()
print('--- hypotheses ---')
show('hier_v4 first 2400 of 3600 file', paths('stat_v4_3600.npz', 2400))
show('hier_v4 rounded positions (3 dp)', (lambda z: np.array([np.hypot(np.diff(np.round(e[:, 0], 3).astype(np.float64)), np.diff(np.round(e[:, 1], 3).astype(np.float64))).sum() for e in z]))(
    np.load(os.path.join(R, 'stat_hier_v4.npz'))))
# subsets of the 20 missions that reproduce "561 +- 199"
p = paths('stat_hier_v4.npz')
for k in range(14, 20):
    hits = []
    for idx in itertools.combinations(range(20), k):
        q = p[list(idx)]
        if round(q.mean()) == 561 and round(q.std()) == 199:
            hits.append(idx)
    if hits:
        print('subset size %d reproducing 561 +- 199 (pop SD): %s' % (k, hits[:5]))
p = paths('stat20_champB.npz')
for k in range(14, 20):
    hits = []
    for idx in itertools.combinations(range(20), k):
        q = p[list(idx)]
        if round(q.mean()) == 469 and round(q.std()) == 96:
            hits.append(idx)
    if hits:
        print('champB subset size %d reproducing 469 +- 96 (pop SD): %s' % (k, hits[:5]))
