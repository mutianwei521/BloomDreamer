import numpy as np
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

def enclose(x, y, field, xs, ys, thr=0.5):
    pts = np.stack([x, y], 1)
    try: hull = ConvexHull(pts)
    except: return 0.0
    poly = MplPath(pts[hull.vertices])
    cx, cy = x.mean(), y.mean()
    X, Y = np.meshgrid(xs, ys)
    near = (np.hypot(X-cx, Y-cy) < 90.0) & (field >= thr) & ~np.isnan(field)
    if near.sum() < 5: return float("nan")
    return poly.contains_points(np.stack([X[near], Y[near]], 1)).mean()

print("P3a: Disturbance Robustness (gen17d, current gradient)")
print(f"{'Current (m/s)':>13} {'Laps':>10} {'Return':>12} {'Contain':>10} {'Path(m)':>10}")
print("-" * 58)
for cur in ["0.05", "0.08", "0.10", "0.15"]:
    z = np.load(f"/root/dual_rssm_data/p3a_cur{cur}.npz")
    laps_l, rets_l, encs_l, paths_l = [], [], [], []
    for i in range(4):
        e = z[f"ep{i}"]
        x, y = e[:,0], e[:,1]
        n = len(x)
        ang = np.unwrap(np.arctan2(y-y.mean(), x-x.mean()))
        laps_l.append(abs(np.diff(ang).sum()/(2*np.pi)))
        rets_l.append(e[-1,4]/n)
        fl = z.get(f"f{i}")
        encs_l.append(enclose(x, y, fl, z["fx"], z["fy"]) if fl is not None else float("nan"))
        paths_l.append(np.hypot(np.diff(x), np.diff(y)).sum())
    print(f"{cur:>13} {np.mean(laps_l):>5.1f}±{np.std(laps_l):>3.1f} "
          f"{np.mean(rets_l):>6.1f}±{np.std(rets_l):>4.1f} "
          f"{np.nanmean(encs_l):>5.1%} "
          f"{np.mean(paths_l):>6.0f}±{np.std(paths_l):>3.0f}")
