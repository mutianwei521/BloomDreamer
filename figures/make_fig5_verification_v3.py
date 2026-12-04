"""Figure 5 (version 3: aligned panel headers) — trajectory-level verification of
the deployed full system (champB + deployment wrapper), six missions from the
n = 20 run.

Same panels and missions as make_fig5_verification.py.  Every panel header is
now one font size (6.5 pt): the bold letter and the bold title share a baseline,
the subtitle starts under the title, and 5 pt of clear space separate the
subtitle from the top of the map.  The header starts at the left edge of the
map.  The canvas height is unchanged, so the figure drops into the manuscript
at the same size.  No grey text; every font is Arial.
Output: fig4_champion_verification_v3.png / .pdf / .svg (the stem keeps its
historical name)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

plt = fs.plt
ARIAL = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'svg.fonttype': 'none', 'pdf.fonttype': 42,
         'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
         'mathtext.bf': 'Arial:bold'}
NPZ = "stat_hier_v4.npz"
PANELS = [  # same missions as the original figure / caption
    (NPZ, 13, "High-quality encirclement"),
    (NPZ, 7, "High-quality encirclement"),
    (NPZ, 0, "Typical success"),
    (NPZ, 9, "Multi-patch residual failure"),
    (NPZ, 3, "Offset-orbit failure"),
    (NPZ, 11, "Offset-orbit failure"),
]
# row gap widened for the two-line header; the bottom margin gives back the same
# height, and the colour bar keeps its distance from the last row of maps
LAYOUT = dict(gy=0.48, bottom=0.58, legend_dy=0.38)


def main():
    fs.setup()
    plt.rcParams.update(ARIAL)
    return fs.map_grid(PANELS, "fig4_champion_verification_v3", side=260.0, scoring=True, ink=True,
                       formats=("png", "pdf", "svg"), head=fs.panel_header, **LAYOUT)


if __name__ == "__main__":
    main()
