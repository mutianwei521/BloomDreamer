"""TOC graphic (ES&T: 8.25 x 4.75 cm = 3.25 x 1.875 in, 600 dpi).

Left: name + one-line message and a small "latent imagination" motif.
Right: a bloom patch with its outbreak-threshold ring, a USV circling it with
its scan beams, and the dashed arc the world model imagines ahead.

Output keeps the existing file name: toc_graphic.png (+ .tiff for submission)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Arc  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

plt = fs.plt
NAVY = "#0e2a5c"
W, H = 3.25, 1.875

if __name__ == "__main__":
    fs.setup()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ------------------------------------------------------------ lake panel
    lake = FancyBboxPatch((1.42, 0.10), 1.73, 1.675, boxstyle="round,pad=0,rounding_size=0.09",
                          fc="#e8f4f6", ec="#cfe5ea", lw=0.6, zorder=0)
    ax.add_patch(lake)

    # bloom patch (Gaussian) clipped to the lake panel
    gx, gy, sig = 2.42, 0.98, 0.34
    X, Y = np.meshgrid(np.linspace(1.42, 3.15, 520), np.linspace(0.10, 1.775, 500))
    C = np.exp(-((X - gx) ** 2 + (Y - gy) ** 2) / (2 * sig ** 2))
    C = C + 0.05 * np.exp(-((X - gx + 0.25) ** 2 + (Y - gy - 0.3) ** 2) / (2 * 0.18 ** 2))
    im = ax.imshow(np.clip(C, 0, 1), origin="lower", extent=(1.42, 3.15, 0.10, 1.775),
                   cmap=fs.BLOOM, vmin=0, vmax=1, interpolation="bilinear", zorder=1)
    im.set_clip_path(lake)
    r50 = sig * np.sqrt(2 * np.log(2))
    ax.add_patch(Circle((gx, gy), r50, fill=False, ec=fs.ACCENT, lw=0.9, zorder=3))

    # orbit: solid flown arc, dashed imagined arc, USV glyph at the junction
    R = 0.66
    a0, a1, a2 = -150, 25, 95          # degrees: start, boat, end of imagination
    arc = lambda a, b: Arc((gx, gy), 2 * R, 2 * R, theta1=a, theta2=b,  # noqa: E731
                           lw=1.25, color=NAVY, zorder=4, capstyle="round")
    ax.add_patch(arc(a0, a1))
    ax.add_patch(Arc((gx, gy), 2 * R, 2 * R, theta1=a1, theta2=a2, lw=1.0,
                     color="#5b7fc7", ls=(0, (2.2, 1.6)), zorder=4))
    th = np.deg2rad(a1)
    bx, by = gx + R * np.cos(th), gy + R * np.sin(th)
    hdg = th + np.pi / 2                # tangent (counter-clockwise motion)
    hull = np.array([[0.085, 0], [0.03, 0.034], [-0.065, 0.034], [-0.08, 0.018],
                     [-0.08, -0.018], [-0.065, -0.034], [0.03, -0.034]])
    boat = Polygon(hull, closed=True, fc=NAVY, ec="white", lw=0.5, zorder=7)
    boat.set_transform(Affine2D().rotate(hdg).translate(bx, by) + ax.transData)
    ax.add_patch(boat)
    # scan beams towards the bloom
    for da in (-0.55, -0.2, 0.15):
        ang = np.arctan2(gy - by, gx - bx) + da
        L = 0.30
        ax.plot([bx + 0.09 * np.cos(ang), bx + L * np.cos(ang)],
                [by + 0.09 * np.sin(ang), by + L * np.sin(ang)],
                color=NAVY, lw=0.45, alpha=0.45, zorder=5)
    # arrow head on the imagined arc
    th2 = np.deg2rad(a2)
    ex, ey = gx + R * np.cos(th2), gy + R * np.sin(th2)
    t2 = th2 + np.pi / 2
    ax.annotate("", xy=(ex + 0.01 * np.cos(t2), ey + 0.01 * np.sin(t2)),
                xytext=(ex - 0.07 * np.cos(t2), ey - 0.07 * np.sin(t2)),
                arrowprops=dict(arrowstyle="-|>", color="#5b7fc7", lw=0.9,
                                mutation_scale=6, shrinkA=0, shrinkB=0), zorder=6)

    # ------------------------------------------------------------ text block
    ax.text(0.13, 1.42, "BloomDreamer", fontsize=9.5, fontweight="bold", color=NAVY,
            ha="left", va="center")
    ax.text(0.13, 1.08, "A world-model USV learns\nto encircle harmful\nalgal blooms",
            fontsize=7.2, color="#1f2a37", ha="left", va="top", linespacing=1.25)

    # latent-imagination motif: small cyclic graph
    cx, cy, rr = 0.40, 0.36, 0.14
    ang = np.deg2rad([90, 210, 330])
    nodes = np.column_stack([cx + rr * np.cos(ang), cy + rr * np.sin(ang)])
    for i in range(3):
        j = (i + 1) % 3
        ax.annotate("", xy=nodes[j], xytext=nodes[i], zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color="#c9922a", lw=0.9,
                                    mutation_scale=5, shrinkA=3.2, shrinkB=3.2,
                                    connectionstyle="arc3,rad=-0.25"))
    for p in nodes:
        ax.add_patch(Circle(p, 0.028, fc="#fdf3dc", ec="#c9922a", lw=0.7, zorder=5))
    ax.add_patch(Circle((cx, cy), 0.034, fc="#c9922a", ec="white", lw=0.5, zorder=5))
    ax.text(0.60, 0.36, "latent\nimagination", fontsize=5.6, color="#8a6400",
            ha="left", va="center", linespacing=1.15)

    fs.save(fig, "toc_graphic", formats=("png", "pdf"))
    # uncompressed TIFF for submission (PIL's compressed TIFF writers crash here)
    from PIL import Image
    Image.open(fs.FIGDIR / "toc_graphic.png").convert("RGB").save(
        fs.FIGDIR / "toc_graphic.tiff", dpi=(600, 600))
    print("saved: docs/figures/toc_graphic.tiff")
