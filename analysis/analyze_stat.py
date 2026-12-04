import numpy as np
from scipy.spatial import ConvexHull
from matplotlib.path import Path as MplPath

def enclose(x, y, field, xs, ys, thr=0.5):
    pts = np.stack([x, y], 1)
    try:
        hull = ConvexHull(pts)
    except:
        return 0.0
    poly = MplPath(pts[hull.vertices])
    cx, cy = x.mean(), y.mean()
    X, Y = np.meshgrid(xs, ys)
    near = (np.hypot(X-cx, Y-cy) < 90.0) & (field >= thr) & ~np.isnan(field)
    if near.sum() < 5: return float("nan")
    return poly.contains_points(np.stack([X[near], Y[near]], 1)).mean()

methods = {
    "gen17d (Full)": ("stat_gen17d.npz", "log"),
    "BC only": ("stat_ablate_bc_only.npz", "log"),
    "No anchor": ("stat_ablate_no_anchor.npz", "log"),
    "Single head": ("stat_ablate_single_head.npz", "log"),
    "Unfrozen dyn": ("stat_ablate_unfreeze.npz", "log"),
    "No BC init": ("stat_ablate_no_bc.npz", "log"),
    "Short dream": ("stat_ablate_short_dream.npz", "log"),
    "Expert": ("stat_expert.npz", "collect"),
    "Random": ("stat_random.npz", "collect"),
}

print(f"{'Method':<16} {'n':>3} {'Laps':>12} {'Return':>12} {'Contain':>12} {'Path(m)':>12}")
print("-" * 70)
for name, (f, mode) in methods.items():
    try:
        z = np.load(f"/root/dual_rssm_data/{f}")
    except:
        print(f"{name:<16} FILE MISSING")
        continue
    if mode == "log":
        laps_l, rets_l, encs_l, paths_l = [], [], [], []
        for i in range(10):
            try:
                e = z[f"ep{i}"]
            except:
                continue
            x, y = e[:,0], e[:,1]
            n = len(x)
            ang = np.unwrap(np.arctan2(y-y.mean(), x-x.mean()))
            laps = abs(np.diff(ang).sum()/(2*np.pi))
            ret = e[-1,4]/n
            fl = z.get(f"f{i}")
            enc = enclose(x, y, fl, z["fx"], z["fy"]) if fl is not None else float("nan")
            path = np.hypot(np.diff(x), np.diff(y)).sum()
            laps_l.append(laps); rets_l.append(ret); encs_l.append(enc); paths_l.append(path)
    else:  # collect format
        ep, rew, pose = z["episode"], z["rewards"], z["pose"]
        laps_l, rets_l, encs_l, paths_l = [], [], [], [0]*10
        for e in np.unique(ep):
            m = ep==e
            rets_l.append(rew[m].sum()/m.sum())
            laps_l.append(0)  # can't compute from collect format
            encs_l.append(float("nan"))
            paths_l.append(np.hypot(np.diff(pose[m,0]), np.diff(pose[m,1])).sum())
    n = len(rets_l)
    if n == 0: continue
    print(f"{name:<16} {n:>3} "
          f"{np.mean(laps_l):>5.1f}±{np.std(laps_l):>4.1f} "
          f"{np.mean(rets_l):>6.1f}±{np.std(rets_l):>4.1f} "
          f"{np.nanmean(encs_l):>5.1%}±{np.nanstd(encs_l):>4.1%} "
          f"{np.mean(paths_l):>6.0f}±{np.std(paths_l):>4.0f}")
