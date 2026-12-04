import numpy as np
z = np.load("/root/dual_rssm_data/patches_anim.npz")   # BC1's animation log
for i in [1, 2]:                                        # the good episodes
    e = z[f"ep{i}"]
    yaw = e[:, 2]
    n = len(yaw)
    dyaw = np.diff(np.unwrap(yaw))
    total_rot = dyaw.sum() / (2 * np.pi)
    print(f"BC1 ep{i}: self-rot {total_rot:+.2f} turns over {n} steps "
          f"({total_rot/n*12*57.3:.0f} deg/s avg)")
