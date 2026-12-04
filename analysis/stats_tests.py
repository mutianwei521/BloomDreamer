import numpy as np
from scipy import stats
import sys
sys.path.insert(0, '/root/dual_rssm_data')

def honest_enc(path):
    from scipy.spatial import ConvexHull
    from matplotlib.path import Path as MplPath
    z = np.load(path)
    fx, fy = z['fx'], z['fy']
    X, Y = np.meshgrid(fx, fy)
    out = []
    i = 0
    while f'ep{i}' in z.files:
        e, f = z[f'ep{i}'], z.get(f'f{i}')
        x, y = e[:, 0], e[:, 1]
        if f is None:
            out.append(0.0); i += 1; continue
        cx, cy = x.mean(), y.mean()
        near = ((np.hypot(X - cx, Y - cy) < 90.0) & (f >= 0.5)
                & ~np.isnan(f))
        if near.sum() < 5:
            out.append(0.0)
        else:
            hull = ConvexHull(np.stack([x, y], 1))
            poly = MplPath(np.stack([x, y], 1)[hull.vertices])
            out.append(float(poly.contains_points(
                np.stack([X[near], Y[near]], 1)).mean()))
        i += 1
    return np.array(out)

sysB = honest_enc('/root/dual_rssm_data/stat_hier_v4.npz')      # champB+wrapper
sysJ = honest_enc('/root/dual_rssm_data/stat_champJ_v4_20.npz') # champJ+wrapper
g17 = honest_enc('/root/dual_rssm_data/stat20_gen17d.npz')
exp = honest_enc('/root/dual_rssm_data/stat20_expert.npz')

print('n:', len(sysB), len(sysJ), len(g17), len(exp))
print('means: sysB %.3f sysJ %.3f gen17d %.3f expert %.3f'
      % (sysB.mean(), sysJ.mean(), g17.mean(), exp.mean()))

def report(name, a, b):
    u, p = stats.mannwhitneyu(a, b, alternative='two-sided')
    d = a.mean() - b.mean()
    # bootstrap 95% CI of mean difference
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(10000):
        aa = rng.choice(a, len(a), replace=True)
        bb = rng.choice(b, len(b), replace=True)
        boots.append(aa.mean() - bb.mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f'{name}: diff {d*100:+.1f}pp 95%CI [{lo*100:+.1f},{hi*100:+.1f}]  U p={p:.4f}')

report('full system (champB) vs gen17d', sysB, g17)
report('full system (champJ) vs gen17d', sysJ, g17)
report('pooled systems vs gen17d', np.concatenate([sysB, sysJ]), g17)
report('full system (champB) vs expert', sysB, exp)
report('pooled systems vs expert', np.concatenate([sysB, sysJ]), exp)
# equivalence: is diff within +-15pp? (TOST via bootstrap CI)
pool = np.concatenate([sysB, sysJ])
d = pool.mean() - exp.mean()
rng = np.random.default_rng(1)
boots = []
for _ in range(10000):
    aa = rng.choice(pool, len(pool), replace=True)
    bb = rng.choice(exp, len(exp), replace=True)
    boots.append(aa.mean() - bb.mean())
lo, hi = np.percentile(boots, [2.5, 97.5])
inside = (lo > -0.15) or (hi < 0.15)
print(f'TOST-style: pooled-system minus expert diff {d*100:+.1f}pp, 95%CI [{lo*100:+.1f},{hi*100:+.1f}], within +-15pp: {lo > -0.15 and hi < 0.15}')
