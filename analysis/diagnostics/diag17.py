import numpy as np
for arm in ["gen17a","gen17b","gen17c","gen17d","gen17e","gen17f"]:
    try:
        z = np.load(f"/root/dual_rssm_data/scr17_{arm}.npz")
    except Exception:
        print(arm, "pending"); continue
    stats = []
    for i in range(4):
        e = z[f"ep{i}"]
        x, y, yaw = e[:,0], e[:,1], e[:,2]
        n = len(yaw)
        seg = np.hypot(np.diff(x), np.diff(y))
        rot = np.diff(np.unwrap(yaw)).sum() / (2*np.pi)
        ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
        laps = np.diff(ang).sum() / (2*np.pi)
        stats.append((seg.sum(), laps, rot/laps if abs(laps)>0.3 else 99, e[-1,4]/n))
    laps_arr = [s[1] for s in stats]
    good = sum(1 for s in stats if abs(s[1])>=1.5 and abs(s[2])<=3.5)
    print(f"{arm}: laps {['%.1f'%l for l in laps_arr]} | rot/lap {['%.1f'%s[2] for s in stats]} | ret {['%.1f'%s[3] for s in stats]} | GOOD {good}/4")
