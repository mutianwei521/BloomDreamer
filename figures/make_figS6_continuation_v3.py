#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SI Figure S6 (version 3) - champion continuation vs from-scratch
retraining (gen11 vs gen12), plain Origin / journal style.

Figure contract.  Claim: after a reward change, continuing from the
champion keeps the boundary-hugging skill that from-scratch training loses.
Evidence: (a) orbit laps, (b) return per step and (c) path length of the two
runs.  Values as in make_figS6_continuation.py (generation-11/12
experiment, project log).  The canvas is the SI print width (5.68 in), so
the point sizes are true print sizes.
Output: si_figS6_continuation_v3.png / .pdf / .svg
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import originstyle as ost  # noqa: E402

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
                     'svg.fonttype': 'none', 'pdf.fonttype': 42})
ost.setup()

OUT = HERE.parents[1] / 'docs' / 'figures' / 'si_figS6_continuation_v3.png'
VEC = HERE.parents[1] / 'docs' / 'figures' / 'vector' / 'si_figS6_continuation_v3'
W, H = 5.68, 2.05

DATA = [  # letter, y label, (from-scratch gen11, continuation gen12), y range, y ticks, decimals
    ('a', 'Orbit laps per episode', (0.7, 3.4), (0.0, 4.0), [0, 1, 2, 3, 4], 1),
    ('b', 'Return per step', (-28.0, -6.3), (-34.0, 4.0), [-30, -20, -10, 0], 1),
    ('c', 'Path length (m)', (150.0, 491.0), (0.0, 600.0), [0, 200, 400, 600], 0),
]
FILL = [ost.GREY_FILL, ost.BLUE]         # from-scratch, champion continuation


def fmt(v, dec):
    return ('%.*f' % (dec, v)).replace('-', '\u2212')


def main():
    fig = ost.canvas(W, H)
    for k, (letter, ylab, vals, ylim, yticks, dec) in enumerate(DATA):
        x0 = 0.62 + k * 1.78
        ax = ost.axes_in(fig, x0, 0.22, 1.36, 1.45)
        ost.letter(fig, x0 - 0.03, 0.30, letter)   # just above the top-left corner of the frame
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(*ylim)
        ax.set_xticks([])
        ax.set_yticks(yticks)
        if ylim[0] < 0:
            ax.axhline(0, color=ost.INK, lw=0.8, zorder=2)
        for x, v, c in zip((0, 1), vals, FILL):
            ax.bar(x, v, width=0.58, color=c, edgecolor=ost.INK, linewidth=0.6, zorder=3)
            ax.annotate(fmt(v, dec), xy=(x, v), xytext=(0, 3 if v >= 0 else -3), textcoords='offset points',
                        ha='center', va='bottom' if v >= 0 else 'top', fontsize=6.0, color=ost.INK)
        ost.label(ax, None, ylab)
    handles = [Patch(facecolor=ost.GREY_FILL, edgecolor=ost.INK, linewidth=0.6, label='From-scratch training (gen11)'),
               Patch(facecolor=ost.BLUE, edgecolor=ost.INK, linewidth=0.6, label='Champion continuation (gen12)')]
    ost.legend(fig, handles, loc='upper center', anchor=(0.5, 0.995), ncol=2, columnspacing=2.2)
    ost.save(fig, str(OUT), str(VEC), dpi=600)


if __name__ == '__main__':
    main()
