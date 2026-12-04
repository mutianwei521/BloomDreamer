import numpy as np
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

def enclose(x, y, field, xs, ys, thr=0.5):
    pts = np.stack([x, y], 1)
    hull = ConvexHull(pts)
    poly = MplPath(pts[hull.vertices])
    cx, cy = x.mean(), y.mean()
    X, Y = np.meshgrid(xs, ys)
    near = (np.hypot(X - cx, Y - cy) < 90.0) & (field >= thr) & ~np.isnan(field)
    if near.sum() < 5: return float("nan")
    return poly.contains_points(np.stack([X[near], Y[near]], 1)).mean()

for arm in ["gen19a", "gen19b"]:
    try:
        z = np.load(f"/root/dual_rssm_data/accept_{arm}.npz")
    except Exception:
        print(arm, "pending"); continue
    print(f"=== {arm} (BACKGROUND FIELD) ===")
    for i in range(4):
        e = z[f"ep{i}"]
        x, y, yaw = e[:,0], e[:,1], e[:,2]
        n = len(yaw)
        seg = np.hypot(np.diff(x), np.diff(y))
        ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
        laps = np.diff(ang).sum() / (2*np.pi)
        f = z.get(f"f{i}")
        frac = enclose(x, y, f, z["fx"], z["fy"]) if f is not None else float("nan")
        print(f"  ep{i}: path {seg.sum():.0f}m | {abs(laps):.1f} laps | enclosed {frac*100:.0f}% | ret {e[-1,4]/n:+.2f}")
