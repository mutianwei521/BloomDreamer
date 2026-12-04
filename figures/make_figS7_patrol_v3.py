"""SI Figure S7 (version 3: one full-width map, no side column) — multi-patch
autonomous patrol (Mission 1: 4 patches, 1242 m).

Same content as version 2: trajectory coloured by controller state (blue =
circling by the learned actor, orange = waypoint transit), visit-order badges
on each encircled patch, spawn star, and the mission time-allocation bar.  The
legend and the bar now sit in the empty water of the map (legend upper right,
bar along the bottom), so the right-hand column of version 2 is gone.  The
canvas is the SI print width (5.68 in), so point sizes are true print sizes,
and secondary text is near-black instead of grey.
Output: si_figS7_patrol_v3.png / .pdf / .svg
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt = fs.plt
CIRCLE, TRANSIT = 0, 1
COL = {CIRCLE: fs.BLUE, TRANSIT: fs.ORANGE}
NAME = "si_figS7_patrol_v3"
W, PW = 5.68, 5.00                  # canvas width (SI print width) and map width, inches
LEFT, TOP, BOT = 0.56, 0.48, 0.42   # map position, top and bottom margin, inches
TXT = fs.INK                        # secondary text: near-black, not grey


def main():
    fs.setup()
    plt.rcParams.update({'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    z = np.load(fs.DATA / "patrol_result.npz", allow_pickle=False)
    ep, F, fx, fy = z["ep0"], z["f0"], z["fx"], z["fy"]
    x, y, st, pid = ep[:, 0], ep[:, 1], ep[:, 5].astype(int), ep[:, 6].astype(int)
    path = float(np.hypot(np.diff(x), np.diff(y)).sum())
    n_c, n_t = int((st == CIRCLE).sum()), int((st == TRANSIT).sum())
    print(f"patrol ep0: path {path:.0f} m, circle {n_c} steps, transit {n_t} steps, "
          f"patches {pid.max()}")

    # window centred on the trajectory (not on the mapped domain)
    from scipy.spatial import ConvexHull
    pts_h = np.column_stack([x, y])[ConvexHull(np.column_stack([x, y])).vertices]
    hx0, hx1 = pts_h[:, 0].min() - 55, pts_h[:, 0].max() + 55
    hy0, hy1 = pts_h[:, 1].min() - 45, pts_h[:, 1].max() + 45
    ph = PW * (hy1 - hy0) / (hx1 - hx0)
    H = TOP + ph + BOT
    fig = plt.figure(figsize=(W, H))
    ax = fs.add_axes_in(fig, LEFT, TOP, PW, ph)
    ax.set_xlim(hx0, hx1)
    ax.set_ylim(hy0, hy1)
    ax.set_aspect("equal", adjustable="box")
    fs.draw_field(ax, F, fx, fy)
    # trajectory by controller state, white casing underneath
    pts = np.column_stack([x, y])
    cuts = np.flatnonzero(np.diff(st) != 0) + 1
    starts, ends = np.r_[0, cuts], np.r_[cuts, len(st)]
    casings, runs = [], []
    for a, b in zip(starts, ends):
        segs = np.stack([pts[a:b - 1], pts[a + 1:b]], axis=1)
        casings.append(segs)
        runs.append((st[a], segs))
    ax.add_collection(LineCollection(np.concatenate(casings), colors="white",
                                     linewidths=2.9, alpha=0.9, zorder=4.5,
                                     capstyle="round", joinstyle="round"))
    for state, segs in runs:
        ax.add_collection(LineCollection(segs, colors=COL[state], linewidths=1.2,
                                         zorder=5, capstyle="round", joinstyle="round"))
    ax.update_datalim(pts)
    fs.draw_spawn(ax, x[0], y[0])
    # visit-order badges at the circling centroid of each patch
    for k in range(pid.max() + 1):
        m = (pid == k) & (st == CIRCLE)
        if not m.any():
            continue
        bx_, by_ = x[m].mean(), y[m].mean()
        ax.plot(bx_, by_, "o", ms=9, mfc="white", mec=fs.BLUE, mew=1.0, zorder=9)
        ax.text(bx_, by_, str(k + 1), ha="center", va="center", fontsize=6.5,
                fontweight="bold", color=fs.BLUE, zorder=10)

    # mission time allocation: one bar centred in the empty water at the bottom of the map
    # (the band between the shore wedge at the lower left and the right frame)
    fc, ft = n_c / (n_c + n_t), n_t / (n_c + n_t)
    bx0, bx1, by, bh = -170.0 + 12.5, hx1 - 17.0, hy0 + 14.0, 11.0
    L = bx1 - bx0
    ax.add_patch(plt.Rectangle((bx0, by - bh / 2), fc * L, bh, fc=fs.BLUE, ec="white", lw=0.6, zorder=6))
    ax.add_patch(plt.Rectangle((bx0 + fc * L, by - bh / 2), ft * L, bh, fc=fs.ORANGE, ec="white", lw=0.6,
                               zorder=6))
    ax.text(bx0 + fc * L / 2, by, f"Circling {fc * 100:.0f}% \u00b7 {n_c:,} steps", ha="center", va="center",
            fontsize=5.5, color="white", fontweight="bold", zorder=7)
    ax.text(bx0 + (fc + ft / 2) * L, by, f"Transit {ft * 100:.0f}% \u00b7 {n_t:,} steps", ha="center", va="center",
            fontsize=5.5, color=TXT, fontweight="bold", zorder=7)
    ax.text(bx0, by + bh / 2 + 5, "Mission time allocation", ha="left", va="bottom", fontsize=6.0, color=TXT,
            fontweight="bold", zorder=7)

    fs.style_map_axes(ax)
    ax.set_xlabel("x (m)", labelpad=1.5)
    ax.set_ylabel("y (m)", labelpad=1.5)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    xh = ax.yaxis.label.get_window_extent(renderer=rend).x0 / fig.dpi   # heading starts above the y label
    fig.text(xh / W, 1 - 0.14 / H, "Multi-patch autonomous patrol", fontsize=8, fontweight="bold",
             color=fs.INK, ha="left", va="center")
    fig.text(xh / W, 1 - 0.315 / H,
             f"Mission 1 \u00b7 4 patches encircled \u00b7 {path:.0f} m in 3600 steps (5 min)",
             fontsize=5.8, color=TXT, ha="left", va="center")

    # legend inside the empty upper-right water
    handles = [
        Line2D([], [], color=fs.BLUE, lw=1.6, label="Circling (learned actor)"),
        Line2D([], [], color=fs.ORANGE, lw=1.6, label="Transit (waypoint nav.)"),
        Line2D([], [], marker="o", ms=6, mfc="white", mec=fs.BLUE, mew=1.0, ls="none",
               label="Patch (visit order)"),
        Line2D([], [], color=fs.ACCENT, lw=1.1, label="Outbreak threshold (c = 0.5)"),
        Line2D([], [], marker="*", ms=7.5, mfc="white", mec=fs.INK, mew=0.8, ls="none",
               label="Spawn"),
    ]
    leg = ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.994, 0.994), handlelength=1.5,
                    handletextpad=0.5, labelspacing=0.55, borderaxespad=0.5, borderpad=0.6, fontsize=6.0,
                    frameon=True)
    leg.set_zorder(10)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_alpha(0.88)
    leg.get_frame().set_edgecolor(fs.GRID)
    leg.get_frame().set_linewidth(0.5)

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    print(f"  heading x {xh:.2f} in; bar x {bx0:.0f}..{bx1:.0f} m")
    for t in ax.texts[-3:]:
        bb = t.get_window_extent(renderer=rend)
        print(f"  '{t.get_text()}': {bb.width / fig.dpi:.2f} in wide")
    bb = leg.get_window_extent(renderer=rend)
    inv = ax.transData.inverted()
    (lx0, ly0), (lx1, ly1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    print(f"  legend box in map metres: x {lx0:.0f}..{lx1:.0f}, y {ly0:.0f}..{ly1:.0f}; "
          f"bar segments {fc * L:.0f} m and {ft * L:.0f} m")
    return fig


if __name__ == "__main__":
    fig = main()
    fig.savefig(fs.FIGDIR / f"{NAME}.png", dpi=600, facecolor="white")
    fig.savefig(fs.VECDIR / f"{NAME}.pdf", facecolor="white")
    fig.savefig(fs.VECDIR / f"{NAME}.svg", facecolor="white")
    print("saved", NAME, "png / pdf / svg")
