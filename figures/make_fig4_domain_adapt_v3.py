"""Figure 4 (version 3: aligned panel headers) — champion verification on
realistic gradient fields.

(A) realistic field (background 0.12 + smooth + speckle variation),
(B) raw champion-lineage actor (realS): drift failure, shown at the common
    scale with a full-track inset (the vehicle leaves the mapped area),
(C) occasional raw-policy success, (D) realS + deployment wrapper: rescued.

Same missions, panels and layout as make_fig4_domain_adapt.py (real20_realS.npz
ep1 / ep0 and real20_realS_v4.npz ep3).  Every panel header is now one font
size (7.0 pt here, 6.5 pt in Figures 2 and 5): the bold letter and the bold title share a baseline, the subtitle
starts under the title, and 5 pt of clear space separate the subtitle from the
top of the map.  The header starts at the left edge of the map.  The row gap is
widened for the two-line header; the bottom margin gives back the same canvas
height, so the figure drops into the manuscript at the same size.  No grey
text; every font is Arial.
Output: fig5_domain_adapt_v3.png / .pdf / .svg (the stem keeps its historical name)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

plt = fs.plt
ARIAL = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'svg.fonttype': 'none', 'pdf.fonttype': 42,
         'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
         'mathtext.bf': 'Arial:bold'}
# this figure is printed narrower (5.20 in) than Figures 2 and 5 (5.77 in), so its
# header is 7.0 pt here to print at the same size as their 6.5 pt
HEAD = dict(size=7.0, indent=10.0)
RAW, WRAP = "real20_realS.npz", "real20_realS_v4.npz"
SIDE = 260.0


def main():
    fs.setup()
    plt.rcParams.update(ARIAL)
    W, left, top, gx, gy = 6.75, 0.47, 0.30, 0.28, 0.48
    pw = (W - left - 0.08 - gx) / 2
    H = top + 2 * pw + gy + 0.92
    fig = plt.figure(figsize=(W, H))
    axes = fs.grid_axes(fig, 2, 2, left=left, top=top, w=pw, h=pw, gx=gx, gy=gy)

    # (A) field only: the realistic field of mission (B), same window
    epB, FB, fx, fy = fs.load_episode(RAW, 1)
    cx, cy = -10.0, 30.0
    ax = axes[0, 0]
    ax.set_xlim(cx - SIDE / 2, cx + SIDE / 2)
    ax.set_ylim(cy - SIDE / 2, cy + SIDE / 2)
    ax.set_aspect("equal", adjustable="box")
    fs.draw_field(ax, FB, fx, fy)
    fs.style_map_axes(ax)
    fs.panel_header(ax, "a", "Realistic gradient field",
                    "Background c = 0.12 + smooth and speckle variation", **HEAD)

    # (B) raw actor drift failure, common scale + full-track inset.  No hull /
    # scoring circle here: the hull spans the whole 700-m drift (0 %, no contact).
    ax = axes[0, 1]
    m = fs.map_panel_custom(ax, epB, FB, fx, fy, cx, cy, SIDE, scoring_circle=False, show_hull=False)
    axi = fs.overview_inset(ax, epB, FB, fx, fy, (cx, cy, SIDE), rect=(0.505, 0.755, 0.47, 0.151))
    axi.text(0.0, 1.0, "full mission track", transform=axi.transAxes, fontsize=5.5, color=fs.MUTED,
             ha="left", va="bottom")
    ax.annotate("leaves mapped area", xy=(cx - SIDE / 2 + 2, 72), xytext=(cx - SIDE / 2 + 22, 108), fontsize=6,
                color=fs.MUTED, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-|>", color=fs.MUTED, lw=0.6, shrinkA=0, shrinkB=1))
    fs.panel_header(ax, "b", "Raw champion (realS): drift failure", m[0], **HEAD)
    print("  (B)", m[0])

    # (C) occasional raw success, (D) wrapper rescue
    ax = axes[1, 0]
    info = fs.map_panel(ax, RAW, 0, side=SIDE, scoring_circle=True)
    fs.panel_header(ax, "c", "Raw champion (realS): occasional success", info["metrics"], **HEAD)
    print("  (C)", info["metrics"])
    ax = axes[1, 1]
    info = fs.map_panel(ax, WRAP, 3, side=SIDE, scoring_circle=True)
    fs.panel_header(ax, "d", "realS + deployment wrapper: rescued", info["metrics"], **HEAD)
    print("  (D)", info["metrics"])

    fs.edge_tick_labels(axes)
    for ax in axes[-1]:
        ax.set_xlabel("x (m)", labelpad=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("y (m)", labelpad=1.5)

    # two legend rows: colour bars, then symbol legend
    yb = top + 2 * pw + gy + 0.40
    fs.time_legend(fig, (left, yb, 0.8, 0.075), axes, label="Mission time")
    fs.concentration_legend(fig, (left + 1.25, yb, 1.1, 0.075))
    fs.map_legend(fig, yb + 0.33, left, scoring=True)

    print("  grey texts turned to ink:", fs.ink_grey_text(fig))
    fs.save(fig, "fig5_domain_adapt_v3", formats=("png", "pdf", "svg"))
    return fig


if __name__ == "__main__":
    main()
