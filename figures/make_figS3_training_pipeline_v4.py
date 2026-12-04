#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SI Figure S3 (version 4) - training pipeline of BloomDreamer, as a compact
four-stage flow with small scenes and pictograms and no grey text.

Same stages and numbers as version 3:
  1 Data collection (local simulator): 24 expert episodes and 8 champion
    episodes, including failure states, are merged into one replay dataset.
  2 World-model training (GPU server): dynamics RSSM, 150 epochs, then
    frozen; environment RSSM, 150 epochs, KL-balanced.
  3 Policy training (GPU server): behaviour-cloning warm start, 5,000 epochs;
    5 rounds in which the world model and the reward are fine-tuned for 100
    iterations and the actor and the critic for 2,000 iterations, with a
    behaviour-cloning anchor of 0.7.
  4 Acceptance test (local simulator): 4-6 closed-loop episodes, behavioural
    metrics, convex-hull containment; pass with at least 3 of 4 episodes at
    at least 50%; otherwise a single-variable diagnosis and a new generation.
The stage rows are packed with 0.08 in gaps and a narrow label column, every
secondary line is near-black instead of grey, and no bar stands in front of
the title.  The canvas is the SI print width (5.68 in), so point sizes are
true print sizes.  Output: si_figS3_training_pipeline_v4.png / .pdf / .svg
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib.pyplot as plt  # noqa: E402
import panelstyle as ps  # noqa: E402
import illus as il  # noqa: E402

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
                     'svg.fonttype': 'none', 'pdf.fonttype': 42})

OUT = HERE.parents[1] / 'docs' / 'figures' / 'si_figS3_training_pipeline_v4.png'
VEC = HERE.parents[1] / 'docs' / 'figures' / 'vector' / 'si_figS3_training_pipeline_v4'
W, H = 5.68, 4.38
LINE = ps.INK
TXT = ps.INK                                 # secondary text: near-black, not grey
X0, X1 = 1.38, 5.58                          # content column
XL = 1.30                                    # loop-back line of the failed test
GAP = 0.08                                   # gap between stage rows
HEIGHTS = (0.66, 0.46, 0.94, 1.53)           # height of each stage row
TOP = 0.46                                   # first row starts under the heading


def rich(x, y, parts, z=30):
    """one text line made of runs (text, colour, weight, size) laid out left to right"""
    rend = ps.fig.canvas.get_renderer()
    for s, color, weight, size in parts:
        t = ps.text(x, y, s, size=size, color=color, weight=weight, z=z)
        x += t.get_window_extent(renderer=rend).width / ps.fig.dpi
    return x


def box(x, y, w, h, color):
    """light rounded tile with a coloured outline"""
    ps.rrect(x, y, w, h, r=0.07, fc=ps.mix(color, 0.92), ec=color, lw=0.8, z=18)


def block(x, y, w, h, title, sub, color, dark, size=5.6, sub_size=5.0):
    """centred two-line tile: bold title, near-black subtitle"""
    box(x, y, w, h, color)
    ps.text(x + w / 2, y + h / 2 - 0.065, title, size=size, color=dark, weight='bold', ha='center', z=22)
    ps.text(x + w / 2, y + h / 2 + 0.075, sub, size=sub_size, color=TXT, ha='center', z=22)
    return dict(top=(x + w / 2, y), bottom=(x + w / 2, y + h), left=(x, y + h / 2), right=(x + w, y + h / 2))


def stage(yc, n, title, machine, color, dark, icon):
    """numbered circle on the spine, bold title and the machine, centred on the row"""
    il.phase_number(0.22, yc - 0.06, n, color, dark, r=0.105)
    ps.text(0.38, yc - 0.06, title, size=6.0, weight='bold', color=dark)
    icon(0.43, yc + 0.09, 0.075, TXT)
    ps.text(0.56, yc + 0.08, machine, size=5.0, color=TXT)


def collect(ry):
    """stage 1: one map with the two trajectory sources, then the dataset; returns the map centre"""
    m = il.scene(X0, ry, 1.06, HEIGHTS[0])
    cx, cy = X0 + 0.51, ry + HEIGHTS[0] / 2
    il.bloom(cx, cy, 0.22, seed=4, th=0.62, amp=0.6)

    def tracks():
        # expert: a tight lap hugging the threshold; champion: an unsteady lap that drifts away
        expert = il.ring(cx, cy, 0.165, 160)
        il.line(expert, ps.DARK['green'], lw=1.0, ls=(0, (1.2, 1.3)), z=14)
        il.head_at(expert[118:128], ps.DARK['green'], size=0.035, z=15)
        th = np.linspace(0.3, 7.2, 260)
        base = 0.165 * (1 + 0.20 * np.sin(3 * th + 0.8) + 0.08 * np.sin(7 * th))
        rr = base * (1 + 0.50 * np.clip((th - 4.2) / 3.0, 0, 1) ** 1.5)
        champ = np.column_stack([cx + rr * np.cos(th), cy + rr * np.sin(th)])
        il.line(champ, ps.VIOLET, lw=1.0, ls=(0, (2.6, 1.7)), z=15)
        il.head_at(champ[-12:], ps.VIOLET, size=0.04, z=16)
    ps.clipped(m, tracks)

    # legend: bold name and the episode count on one line each
    x_end = 0.0
    for y, c, ls, name, detail in ((ry + 0.19, ps.DARK['green'], (0, (1.2, 1.3)), "Expert demos",
                                    " \u00b7 24 episodes \u00d7 2,400 steps"),
                                   (ry + 0.47, ps.DARK['violet'], (0, (2.6, 1.7)), "Champion rollouts",
                                    " \u00b7 8 episodes incl. failures")):
        ps.ax.plot(*zip(ps.PT(2.54, y), ps.PT(2.70, y)), color=c, lw=1.0, ls=ls, zorder=20)
        x_end = max(x_end, rich(2.76, y, [(name, c, 'bold', 5.4), (detail, TXT, 'normal', 5.0)]))
    xa = max(x_end + 0.07, 4.58)
    ps.icon_db(4.98, ry + 0.25, 0.24, ps.GREEN)
    ps.arrow((xa, ry + 0.19), (4.83, ry + 0.22), color=LINE, lw=0.8, ms=5)
    ps.arrow((xa, ry + 0.47), (4.83, ry + 0.29), color=LINE, lw=0.8, ms=5)
    ps.text(4.98, ry + 0.55, "Replay dataset", size=5.4, weight='bold', color=ps.DARK['green'], ha='center')
    return cy


def world_model(ry):
    """stage 2: the observation, two RSSM blocks, then the latent state"""
    yc = ry + HEIGHTS[1] / 2
    ps.icon_fan(1.50, yc, 0.10, ps.NAVY)
    ps.text(1.54, yc, "547-d", size=5.0, color=TXT)
    ps.arrow((1.74, yc), (1.87, yc), color=LINE, lw=0.8, ms=5)
    B1 = block(1.88, ry, 1.00, HEIGHTS[1], "Dynamics RSSM", "150 epochs \u00b7 frozen", ps.BLUE, ps.DARK['blue'])
    ps.arrow(B1['right'], (3.03, yc), color=LINE, lw=0.8, ms=5)
    B2 = block(3.04, ry, 1.20, HEIGHTS[1], "Environment RSSM", "150 epochs \u00b7 KL-balanced", ps.TEAL, ps.DARK['teal'])
    ps.arrow(B2['right'], (4.40, yc), color=LINE, lw=0.8, ms=5)
    il.icon_latent(4.60, yc, 0.26, ps.BLUE)
    ps.text(4.88, yc, "60-d latent", size=5.0, color=TXT)


def policy(ry):
    """stage 3: BC warm start, the dreaming loop with its BC anchor, the checkpoint"""
    yl = ry + 0.38                                     # centre of the dreaming loop
    box(X0, ry + 0.03, 1.02, 0.70, ps.VIOLET)
    ps.icon_anchor(1.60, ry + 0.25, 0.085, ps.VIOLET)
    ps.arrow((1.72, ry + 0.25), (1.84, ry + 0.25), color=LINE, lw=0.7, ms=4)
    il.icon_net(2.00, ry + 0.25, 0.14, ps.VIOLET, layers=(2, 3, 2))
    ps.text(X0 + 0.51, ry + 0.49, "BC warm start", size=5.6, weight='bold', color=ps.DARK['violet'], ha='center')
    ps.text(X0 + 0.51, ry + 0.62, "5,000 epochs", size=5.0, color=TXT, ha='center')
    ps.arrow((2.40, yl), (3.08, yl), color=LINE, lw=0.8, ms=5)
    # dreaming loop: the gaps of the cycle lie at the top (under the title) and at the bottom
    il.loop_arrows(3.36, yl, 0.27, ps.VIOLET, lw=1.0, start=(290, 110))
    il.icon_net(3.23, yl - 0.07, 0.12, ps.VIOLET, layers=(2, 2))
    il.icon_net(3.49, yl - 0.07, 0.12, ps.BLUE, layers=(2, 2))
    ps.text(3.23, yl + 0.115, "actor", size=5.0, color=TXT, ha='center')
    ps.text(3.49, yl + 0.115, "critic", size=5.0, color=TXT, ha='center')
    ps.text(3.36, ry + 0.045, "5 rounds of dreaming", size=5.6, weight='bold', color=ps.DARK['violet'], ha='center')
    ps.text(3.36, ry + 0.77, "world model + reward: 100 iterations", size=5.0, color=TXT, ha='center')
    ps.text(3.36, ry + 0.885, "actor + critic: 2,000 iterations", size=5.0, color=TXT, ha='center')
    # the anchor keeps the actor close to the demonstrations
    ps.arrow((2.30, ry + 0.03), (3.17, yl - 0.13), color=ps.VIOLET, lw=0.7, ms=5, dashed=True, rad=-0.10, z=16)
    ps.text(2.72, ry + 0.25, "BC anchor 0.7", size=5.0, color=ps.DARK['violet'], ha='center', weight='bold')
    ps.arrow((3.64, yl), (4.08, yl), color=LINE, lw=0.8, ms=5)
    ps.icon_flag(4.22, yl, 0.10, ps.GREEN)
    ps.text(4.34, yl - 0.07, "Best checkpoint", size=5.6, weight='bold', color=ps.DARK['green'])
    ps.text(4.34, yl + 0.07, "back to the simulator", size=5.0, color=TXT)


def accept(ry, y_back):
    """stage 4: closed-loop map, metrics, containment gauge, pass test, outcomes"""
    ym = ry + HEIGHTS[0] / 2                            # centre line of the first row of items
    m = il.scene(X0, ry, 0.86, HEIGHTS[0])
    cx = X0 + 0.43
    il.bloom(cx, ym, 0.20, seed=9, th=0.62, amp=0.6)
    track = il.dent_ring(cx, ym, a=0.245, b=0.215, depth=0.075)
    hv = il.hull(track)
    ps.ax.add_patch(ps.Polygon([ps.PT(*p) for p in hv], closed=True, fc=ps.INK, alpha=0.10, ec='none', zorder=12))
    il.line(np.vstack([track, track[0]]), ps.BLUE, lw=1.0, z=14)
    il.line(np.vstack([hv, hv[0]]), ps.INK, lw=0.8, ls=(0, (2.4, 1.6)), z=13)
    items = ((cx, ps.DARK['blue'], "Closed-loop test", "4\u20136 episodes"),
             (2.835, ps.DARK['orange'], "Behavioral metrics", "path \u00b7 laps \u00b7 return"),
             (3.65, ps.DARK['green'], "Containment", "convex hull vs. bloom"))
    for x, dark, title, sub in items:
        ps.text(x, ry + 0.755, title, size=5.4, weight='bold', color=dark, ha='center')
        ps.text(x, ry + 0.875, sub, size=5.0, color=TXT, ha='center')
    ps.arrow((2.26, ym), (2.67, ym), color=LINE, lw=0.8, ms=5)
    il.icon_bars(2.835, ym, 0.17, ps.ORANGE)
    ps.arrow((3.00, ym), (3.41, ym), color=LINE, lw=0.8, ms=5)
    il.gauge(3.65, ry + 0.40, 0.22, 0.68, ps.GREEN)
    ps.arrow((3.89, ym), (4.30, ym), color=LINE, lw=0.8, ms=5)
    D = ps.diamond(4.95, ym, 1.26, 0.62, ["Pass?", "\u22653 of 4 episodes", "\u226550%"], ps.AMBER, ps.DARK['amber'],
                   size=5.4)
    FORK, TILE = ry + 1.03, ry + 1.13
    ps.route([D['bottom'], (4.95, FORK), (2.30, FORK), (2.30, TILE)], color=LINE, lw=0.8, ms=5, r=0.06)
    ps.ax.add_patch(ps.Circle(ps.PT(4.95, FORK), 0.022, fc=LINE, ec='none', zorder=17))
    ps.arrow((4.95, FORK), (4.95, TILE), color=LINE, lw=0.8, ms=5)
    ps.text(5.03, FORK - 0.055, "Yes", size=5.2, weight='bold', color=TXT)
    ps.text(2.40, FORK - 0.055, "No", size=5.2, weight='bold', color=TXT)
    box(X0, TILE, 1.96, 0.40, ps.CORAL)
    il.icon_search(1.60, TILE + 0.20, 0.16, ps.CORAL)
    ps.text(1.80, TILE + 0.15, "Single-variable diagnosis", size=5.6, weight='bold', color=ps.DARK['coral'])
    ps.text(1.80, TILE + 0.29, "change reward, data or config", size=5.0, color=TXT)
    box(4.14, TILE, 1.44, 0.40, ps.GREEN)
    il.icon_trophy(4.34, TILE + 0.20, 0.13, ps.GREEN)
    ps.text(4.52, TILE + 0.15, "Archive", size=5.6, weight='bold', color=ps.DARK['green'])
    ps.text(4.52, TILE + 0.29, "render animation", size=5.0, color=TXT)
    # a failed test starts the next generation
    ps.route([(X0, TILE + 0.20), (XL, TILE + 0.20), (XL, y_back), (X0, y_back)], color=ps.ORANGE, lw=1.0, ms=6, r=0.08)
    ps.text(XL - 0.085, (TILE + 0.20 + y_back) / 2, "next generation", size=5.0, color=ps.DARK['orange'], ha='center',
            rot=90, weight='bold')


def main():
    ps.new_canvas(W, H)
    ps.text(0.14, 0.15, "Training pipeline of BloomDreamer", size=8.0, weight='bold')
    ps.text(0.14, 0.315, "One generation: collect data, train the world model, train the policy, test in closed loop",
            size=5.6, color=TXT)
    rows = ((collect, 1, "Data collection", "local simulator", ps.GREEN, ps.DARK['green'], il.icon_laptop),
            (world_model, 2, "World model", "GPU server", ps.BLUE, ps.DARK['blue'], il.icon_server),
            (policy, 3, "Policy training", "GPU server", ps.VIOLET, ps.DARK['violet'], il.icon_server),
            (accept, 4, "Acceptance test", "local simulator", ps.ORANGE, ps.DARK['orange'], il.icon_laptop))
    y, tops = TOP, []
    for (_, n, title, machine, color, dark, icon), h in zip(rows, HEIGHTS):
        tops.append(y)
        stage(y + h / 2, n, title, machine, color, dark, icon)
        y += h + GAP
    assert abs(y - GAP + 0.09 - H) < 1e-9, 'canvas height does not match the rows'
    ps.ax.plot(*zip(ps.PT(0.22, tops[0] + HEIGHTS[0] / 2 - 0.06), ps.PT(0.22, tops[3] + HEIGHTS[3] / 2 - 0.06)),
               color=ps.LINE, lw=1.2, zorder=3)
    y_map = collect(tops[0])                           # the loop-back line ends at this map
    world_model(tops[1])
    policy(tops[2])
    accept(tops[3], y_map)
    ps.save(str(OUT), dpi=600, out_pdf=str(VEC) + '.pdf')
    ps.fig.savefig(str(VEC) + '.svg', facecolor='white')


if __name__ == '__main__':
    main()
