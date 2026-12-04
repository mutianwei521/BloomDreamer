import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

z = np.load("/root/dual_rssm_data/anim_g10.npz")
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for i in range(4):
    e = z[f"ep{i}"]
    x, y, yaw = e[:, 0], e[:, 1], e[:, 2]
    ax = axes[i]
    # trajectory colored by time
    ax.scatter(x[::8], y[::8], c=np.arange(len(x))[::8], cmap='viridis', s=4)
    ax.plot(x[0], y[0], '*', color='lime', ms=14, mec='k')
    # speed stats
    seg = np.hypot(np.diff(x), np.diff(y))
    # heading vs motion direction mismatch (crab/drift indicator)
    ax.set_title(f"ep{i}: path {seg.sum():.0f}m, mean step {seg.mean():.2f}m", fontsize=9)
    ax.set_aspect('equal')
fig.tight_layout()
fig.savefig("/root/g10_traj.png", dpi=100)
print("saved")
