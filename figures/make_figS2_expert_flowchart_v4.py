#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SI Figure S2 (version 4) - logic of the privileged expert demonstrator,
as an illustrated two-panel figure.

(a) Two top-down scenes: the steering geometry while the expert tracks the
    boundary, and the homing search it uses when the gradient is flat.
(b) The decision flow, with the same nodes and edges as the original
    flowchart: read c and grad c at the boat; a reliable gradient
    (|grad c| >= 0.002) updates the remembered bloom normal; otherwise a
    concentration far from the threshold (|c - 0.5| > 0.2) starts a homing
    ring-scan and the expert cruises toward the last normal; the signed
    deviation d along n aims 3 m inside the boundary; the heading follows the
    tangent with the bloom on starboard; the thrust is base -/+ 0.6 x steering.
    The flow tiles are centred: icon on top, title and subtitle below.
No bars in front of the panel letters.
The canvas is the SI print width (5.68 in), so point sizes are true print
sizes.  Output: si_figS2_expert_flowchart_v4.png / .pdf / .svg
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

OUT = HERE.parents[1] / 'docs' / 'figures' / 'si_figS2_expert_flowchart_v4.png'
VEC = HERE.parents[1] / 'docs' / 'figures' / 'vector' / 'si_figS2_expert_flowchart_v4'
W, H = 5.68, 5.56
LINE = ps.INK


def header(y, letter, title, sub=None):
    """panel heading on the plain page: bold letter, bold title, muted subtitle"""
    ps.text(0.14, y, letter, size=8.0, weight='bold')
    ps.text(0.33, y, title, size=7.0, weight='bold')
    if sub:
        ps.text(0.33, y + 0.19, sub, size=5.6, color=ps.MUTED)


def scene_tracking(x, y, w, h):
    """boundary tracking with the steering geometry"""
    il.scene(x, y, w, h, "Boundary tracking")
    cx, cy = x + 1.86, y + 0.86
    il.bloom(cx, cy, 0.62, seed=11, th=0.62, target=0.40, amp=0.5)
    # gradient in the open water points toward the patch
    for yy in (cy - 0.30, cy, cy + 0.30):
        ps.arrow((x + 0.28, yy), (x + 0.52, yy), color=ps.TEAL, lw=0.8, ms=5, z=14)
    ps.text(x + 0.28, cy - 0.50, "$\\nabla\\!c$", size=6.5, color=ps.DARK['teal'], weight='bold')
    # the boat rides the target line, heading along the tangent (clockwise round the patch)
    bx = cx - 0.248
    ps.boat(bx, cy, np.pi / 2, L=0.17, z=24)
    ps.arrow((bx, cy - 0.09), (bx, cy - 0.50), color=ps.BLUE, lw=1.0, ms=6, z=23)
    ps.text(bx - 0.07, cy - 0.44, "heading", size=5.2, color=ps.DARK['blue'], ha='right', weight='bold', halo=True)
    # normal into the bloom
    ps.arrow((bx + 0.05, cy), (cx - 0.09, cy), color=ps.VIOLET, lw=1.0, ms=6, z=23)
    ps.text(bx + 0.14, cy + 0.09, "$n$", size=6.5, color='white', ha='center', weight='bold')
    # signed distance to the threshold along n: 3 m on the target line
    il.dim((cx - 0.384, cy), (bx - 0.035, cy), il.RED, lw=0.6, ms=3.5)
    ps.text(bx - 0.07, cy - 0.21, "$d$ = 3 m", size=5.2, color=ps.DARK['coral'], ha='right', weight='bold', halo=True)
    # names
    ps.text(cx + 0.12, cy - 0.20, "bloom on\nstarboard", size=5.0, color='white', ha='center', weight='bold', lsp=1.15)
    ps.text(cx + 0.02, cy + 0.475, "threshold", size=5.2, color=il.RED, ha='center', weight='bold')
    ps.text(cx + 0.02, cy + 0.33, "target line", size=5.2, color=il.NAVY, ha='center', weight='bold', halo=True)


def scene_search(x, y, w, h):
    """homing ring-scan when the gradient is flat"""
    il.scene(x, y, w, h, "Homing search")
    cx, cy = x + 1.86, y + 0.88
    il.bloom(cx, cy, 0.58, seed=12, th=0.62, amp=0.5)
    bx, by = x + 0.68, cy + 0.02
    # fan of scan rays and range arcs
    x0, y0 = ps.PT(bx, by)
    for a in (-26, -19.5, -13, -6.5, 6.5, 13, 19.5, 26):
        t = np.deg2rad(a)
        ps.ax.plot([x0 + 0.14 * np.cos(t), x0 + 0.96 * np.cos(t)], [y0 + 0.14 * np.sin(t), y0 + 0.96 * np.sin(t)],
                   color=ps.ORANGE, lw=0.4, alpha=0.4, zorder=10)
    for k, r in enumerate((0.20, 0.34, 0.48, 0.62, 0.76, 0.90, 0.96)):
        ps.ax.add_patch(ps.Arc((x0, y0), 2 * r, 2 * r, theta1=-26, theta2=26, color=ps.ORANGE, lw=0.7,
                               alpha=1.0 - 0.09 * k, zorder=11))
    ps.text(bx + 0.04, by - 0.42, "ring-scan", size=5.8, color=ps.DARK['orange'], weight='bold', halo=True)
    # the nearest crossing of the threshold is kept
    hit = (cx - 0.36, cy + 0.01)
    ps.arrow((bx + 0.11, by), hit, color=ps.ORANGE, lw=1.2, ms=6, z=16)
    ps.ax.add_patch(ps.Circle(ps.PT(*hit), 0.04, fc='white', ec=ps.ORANGE, lw=1.0, zorder=17))
    ps.text(hit[0] + 0.14, hit[1] - 0.005, "nearest crossing", size=5.2, color='white', weight='bold')
    ps.boat(bx, by, 0.0, L=0.17, z=24)
    ps.text(bx - 0.16, by, "weak $\\nabla\\!c$", size=5.2, color=ps.MUTED, ha='right')


def flow():
    """decision flow in centred tiles: icon on top, title, subtitle; equal sizes per row"""
    TH = 0.56                               # tile height
    A = ps.tile(0.14, 3.06, 1.14, TH, "Read $c$ and $\\nabla\\!c$", "at the boat",
                color=ps.TEAL, icon=ps.icon_probe, dark=ps.DARK['teal'])
    D1 = ps.diamond(1.95, 3.34, 0.90, 0.60, ["$\\nabla\\!c$ reliable?", "$\\geq$ 0.002"], ps.AMBER, ps.DARK['amber'],
                    size=5.8)
    D2 = ps.diamond(3.38, 3.34, 1.00, 0.60, ["Far from", "threshold?", "$|c - 0.5| >$ 0.2"], ps.AMBER, ps.DARK['amber'],
                    size=5.8)
    F = ps.tile(4.44, 3.06, 1.14, TH, "Cruise gently", "turn to last $n$",
                color=ps.BLUE, icon=ps.icon_path, dark=ps.DARK['blue'])
    ps.arrow(A['right'], D1['left'], color=LINE, lw=0.9, ms=6)
    ps.arrow(D1['right'], D2['left'], color=LINE, lw=0.9, ms=6)
    ps.text((D1['right'][0] + D2['left'][0]) / 2, 3.23, "No", size=5.6, weight='bold', color=ps.MUTED, ha='center')
    ps.arrow(D2['right'], F['left'], color=LINE, lw=0.9, ms=6)
    ps.text((D2['right'][0] + F['left'][0]) / 2, 3.23, "No", size=5.6, weight='bold', color=ps.MUTED, ha='center')

    C = ps.tile(1.35, 3.94, 1.20, TH, "Update $n$", "bloom normal",
                color=ps.VIOLET, icon=ps.icon_compass, dark=ps.DARK['violet'])
    E = ps.tile(2.78, 3.94, 1.20, TH, "Homing search", "ring-scan",
                color=ps.ORANGE, icon=ps.icon_fan, dark=ps.DARK['orange'])
    ps.arrow(D1['bottom'], C['top'], color=LINE, lw=0.9, ms=6)
    ps.text(D1['bottom'][0] + 0.05, 3.81, "Yes", size=5.6, weight='bold', color=ps.MUTED)
    ps.arrow(D2['bottom'], E['top'], color=LINE, lw=0.9, ms=6)
    ps.text(D2['bottom'][0] + 0.05, 3.81, "Yes", size=5.6, weight='bold', color=ps.MUTED)

    BUS = 4.72
    ps.route([F['bottom'], (F['cx'], BUS), (0.945, BUS), (0.945, 4.88)], color=LINE, lw=0.9, ms=6, r=0.07)
    ps.route([C['bottom'], (C['cx'], BUS)], color=LINE, lw=0.9, head=False, r=0.07)
    ps.route([E['bottom'], (E['cx'], BUS)], color=LINE, lw=0.9, head=False, r=0.07)

    TW = (5.58 - 0.14 - 2 * 0.30) / 3       # three equal tiles across the row
    G = ps.tile(0.14, 4.88, TW, TH, "Signed deviation $d$", "target 3 m inside",
                color=ps.CORAL, icon=ps.icon_target, dark=ps.DARK['coral'])
    Hn = ps.tile(0.14 + TW + 0.30, 4.88, TW, TH, "Heading", "tangent + normal correction",
                 color=ps.BLUE, icon=ps.icon_compass, dark=ps.DARK['blue'])
    I = ps.tile(0.14 + 2 * (TW + 0.30), 4.88, TW, TH, "Thrust", "base $\\mp$ 0.6 \u00d7 steer",
                color=ps.CORAL, icon=ps.icon_prop, dark=ps.DARK['coral'])
    ps.arrow(G['right'], Hn['left'], color=LINE, lw=0.9, ms=6)
    ps.arrow(Hn['right'], I['left'], color=LINE, lw=0.9, ms=6)


def main():
    ps.new_canvas(W, H)
    ps.text(0.14, 0.195, "Expert demonstrator logic", size=8.0, weight='bold')
    ps.text(0.14, 0.385, "Privileged gradient follower \u00b7 evaluated at every control step (12 Hz)",
            size=5.8, color=ps.MUTED)
    header(0.66, "a", "Steering geometry",
           "tracking the boundary (left) and searching when the gradient is flat (right)")
    scene_tracking(0.14, 1.00, 2.64, 1.62)
    scene_search(2.94, 1.00, 2.64, 1.62)
    header(2.84, "b", "Decision flow")
    flow()
    ps.save(str(OUT), dpi=600, out_pdf=str(VEC) + '.pdf')
    ps.fig.savefig(str(VEC) + '.svg', facecolor='white')


if __name__ == '__main__':
    main()
