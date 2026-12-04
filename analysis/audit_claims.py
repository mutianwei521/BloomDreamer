#!/usr/bin/env python3
"""audit_claims.py — Honest audit of all paper claims vs actual data."""
import numpy as np

print("=" * 70)
print("PAPER CLAIMS vs ACTUAL DATA: HONEST AUDIT")
print("=" * 70)

# Load actual data
z10 = np.load("/root/dual_rssm_data/stat_gen17d.npz")
encs = []
for i in range(10):
    e = z10[f"ep{i}"]
    f = z10.get(f"f{i}")
    if f is not None:
        from scipy.spatial import ConvexHull
        from matplotlib.path import Path as MplPath
        x, y = e[:, 0], e[:, 1]
        pts = np.stack([x, y], 1)
        hull = ConvexHull(pts)
        poly = MplPath(pts[hull.vertices])
        cx, cy = x.mean(), y.mean()
        X, Y = np.meshgrid(z10["fx"], z10["fy"])
        near = (np.hypot(X - cx, Y - cy) < 90.0) & (f >= 0.5) & ~np.isnan(f)
        if near.sum() > 5:
            inside = poly.contains_points(np.stack([X[near], Y[near]], 1))
            encs.append(inside.mean())

rets = [z10[f"ep{i}"][-1, 4] / len(z10[f"ep{i}"]) for i in range(10)]

print(f"\nACTUAL gen17d 10-episode data:")
print(f"  Returns: {[f'{r:+.1f}' for r in rets]}")
print(f"  Mean return: {np.mean(rets):+.1f} +/- {np.std(rets):.1f}")
print(f"  Containments: {[f'{e:.0%}' for e in encs]}")
print(f"  Mean containment: {np.mean(encs):.1%} +/- {np.std(encs):.1%}")
n_above_70 = sum(1 for e in encs if e >= 0.7)
n_below_40 = sum(1 for e in encs if e < 0.4)
print(f"  Episodes >= 70%: {n_above_70}/10")
print(f"  Episodes < 40%: {n_below_40}/10")

print("\n" + "=" * 70)
print("ISSUES FOUND:")
print("=" * 70)

issues = [
    ("CRITICAL",
     "Abstract says '79-100% containment'",
     "Actual 10-ep mean: 71.0% +/- 37.1%",
     "Must change abstract to 71.0% +/- 37.1%"),

    ("CRITICAL",
     "Abstract says 'positive per-step returns (+0.12)'",
     "gen19b ep2 ONLY; gen19b mean = -7.0/step",
     "Change to 'one episode achieved positive return'"),

    ("SIGNIFICANT",
     "Return = -28.7/step is only 1.3 above saturation penalty (-30)",
     "Agent is still far from bloom edge most of the time",
     "Must explain d_scale=2.5 harshness"),

    ("SIGNIFICANT",
     "Containment SD (37.1%) is 52% of mean (71.0%)",
     "~30% of episodes have <40% containment",
     "State bimodal distribution explicitly"),

    ("MODERATE",
     "SAC comparison: SAC had no BC warm-start",
     "Not entirely fair comparison",
     "Add note about warm-start advantage"),

    ("MODERATE",
     "Patrol Table 3 shows 4 patches (best) but also 1 patch (worst)",
     "Mission 2 return = -51.7/step is near-failure",
     "Report variability honestly"),

    ("MODERATE",
     "gen14e (d_scale=4.0) achieved -0.69/step but is not in the paper",
     "Paper calls gen17d 'champion' at -28.7/step",
     "Note d_scale metric change explains apparent regression"),
]

for severity, claim, reality, fix in issues:
    print(f"\n[{severity}] {claim}")
    print(f"  Reality: {reality}")
    print(f"  Required fix: {fix}")

n_crit = sum(1 for s, _, _, _ in issues if s == "CRITICAL")
n_sig = sum(1 for s, _, _, _ in issues if s == "SIGNIFICANT")
n_mod = sum(1 for s, _, _, _ in issues if s == "MODERATE")
print(f"\n{'=' * 70}")
print(f"VERDICT: {n_crit} CRITICAL, {n_sig} SIGNIFICANT, {n_mod} MODERATE")
print(f"{'=' * 70}")
