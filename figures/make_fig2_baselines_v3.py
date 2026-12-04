"""Figure 2 (version 3: aligned panel headers) — baseline comparison and
reward-ensemble ablation, trajectories over ground-truth bloom fields (same
missions as the original figure).

Top row: random policy, privileged expert, deployed full system.
Bottom row: single-head reward ablation vs. the full 5-head recipe.

Same panels and missions as make_fig2_baselines.py.  Every panel header is now
one font size (6.5 pt): the bold letter and the bold title share a baseline,
the subtitle starts under the title, and 5 pt of clear space separate the
subtitle from the top of the map.  The header starts at the left edge of the
map.  The canvas height is unchanged, so the figure drops into the manuscript
at the same size.  No grey text; every font is Arial.
Output: fig3_baselines_v3.png / .pdf / .svg (the stem keeps its historical name)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

plt = fs.plt
ARIAL = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'svg.fonttype': 'none', 'pdf.fonttype': 42,
         'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
         'mathtext.bf': 'Arial:bold'}
SINGLE = "stat_ablate_single_head.npz"
PANELS = [
    ("snap_random.npz", 0, "Random policy"),
    ("stat20_expert.npz", 3, "Privileged expert"),
    ("stat_hier_v4.npz", 14, "Full system (champB + wrapper)"),
    (SINGLE, 0, "Single-head ablation"),
    (SINGLE, 3, "Single-head ablation, empty water"),
    ("stat20_gen17d.npz", 0, "Full recipe (5-head ensemble)"),
]
# row gap widened for the two-line header; the bottom margin gives back the same
# height, and the colour bar keeps its distance from the last row of maps
LAYOUT = dict(gy=0.48, bottom=0.58, legend_dy=0.38)


def main():
    fs.setup()
    plt.rcParams.update(ARIAL)
    return fs.map_grid(PANELS, "fig3_baselines_v3", side=260.0, scoring=True, ink=True,
                       formats=("png", "pdf", "svg"), head=fs.panel_header, **LAYOUT)


if __name__ == "__main__":
    main()
