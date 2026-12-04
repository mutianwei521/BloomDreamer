import numpy as np
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

def enclose(x, y, field, xs, ys, thr=0.5):
    pts = np.stack([x, y], 1)
    try:
        hull = ConvexHull(pts)
    except Exception:
        return 0.0
    poly = MplPath(pts[hull.vertices])
    cx, cy = x.mean(), y.mean()
    X, Y = np.meshgrid(xs, ys)
    near = (np.hypot(X - cx, Y - cy) < 90.0) & (field >= thr) & ~np.isnan(field)
    if near.sum() < 5: return float("nan")
    return poly.contains_points(np.stack([X[near], Y[near]], 1)).mean()

arms = ["ablate_bc_only", "ablate_no_anchor", "ablate_single_head",
        "ablate_unfreeze", "ablate_no_bc", "ablate_short_dream"]
for arm in arms:
    try:
        z = np.load(f"/root/dual_rssm_data/abl_{arm}.npz")
    except Exception:
        print(arm, "pending"); continue
    laps_list, rets, encs = [], [], []
    for i in range(4):
        e = z[f"ep{i}"]
        x, y, yaw = e[:,0], e[:,1], e[:,2]
        n = len(yaw)
        seg = np.hypot(np.diff(x), np.diff(y)).sum()
        ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
        laps = abs(np.diff(ang).sum() / (2*np.pi))
        f = z.get(f"f{i}")
        frac = enclose(x, y, f, z["fx"], z["fy"]) if f is not None else float("nan")
        laps_list.append(laps); rets.append(e[-1,4]/n); encs.append(frac)
    good = sum(1 for l in laps_list if l >= 1.5)
    print(f"{arm}: laps {['%.1f'%l for l in laps_list]} | ret {['%.1f'%r for r in rets]} | "
          f"enc {['%.0f%%'%(e*100) if e==e else '?' for e in encs]} | GOOD {good}/4")
