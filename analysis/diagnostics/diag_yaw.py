import numpy as np
z = np.load("/root/dual_rssm_data/anim_g6b.npz")
for i in range(4):
    e = z[f"ep{i}"]
    x, y, yaw = e[:, 0], e[:, 1], e[:, 2]
    n = len(yaw)
    dyaw = np.diff(np.unwrap(yaw))
    total_rot = dyaw.sum() / (2 * np.pi)          # net self-rotations
    cx, cy = x.mean(), y.mean()
    ang = np.unwrap(np.arctan2(y - cy, x - cx))
    laps = np.diff(ang).sum() / (2 * np.pi)        # net orbital revolutions
    flips = int((np.diff(np.signbit(dyaw))).sum()) # heading-rate sign flips
    w = np.abs(dyaw) * 12.0                        # deg/s scale below
    print(f"ep{i}: steps {n} | orbit laps {laps:+.2f} | self-rot {total_rot:+.2f} turns "
          f"| rot/lap {total_rot/laps if abs(laps) > 0.05 else 0:+.2f} | "
          f"heading-rate sign flips {flips} ({flips/n*12:.1f}/s) | "
          f"median |w| {np.median(np.abs(dyaw))*12*57.3:.0f} deg/s")
