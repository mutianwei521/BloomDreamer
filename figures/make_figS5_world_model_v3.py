#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SI Figure S5 (version 3) - world-model prediction accuracy over the
15-step imagination horizon, plain Origin / journal style.

Figure contract.  Claim: the prediction error of the world model does not
grow over the 15-step imagination horizon.  Evidence: (a) scan MSE and
(b) velocity MSE against the imagined step, mean and interquartile range
over 50 held-out seed states, with the step-1 level as a reference line.
Same data as make_figS5_world_model.py (digitised from the original panel
and cross-checked against Table S9).  The canvas is the SI print width
(5.68 in), so the point sizes are true print sizes.
Output: si_figS5_world_model_v3.png / .pdf / .svg
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import originstyle as ost  # noqa: E402

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
                     'svg.fonttype': 'none', 'pdf.fonttype': 42})
ost.setup()

DATA = HERE / 'data' / 's5_world_model.json'
OUT = HERE.parents[1] / 'docs' / 'figures' / 'si_figS5_world_model_v3.png'
VEC = HERE.parents[1] / 'docs' / 'figures' / 'vector' / 'si_figS5_world_model_v3'
W, H = 5.68, 2.55

PANELS = [  # letter, y label, data key, colour, y range, y ticks, tick format
    ('a', 'Scan MSE', 'scan', ost.GREEN, (0.065, 0.128), [0.07, 0.08, 0.09, 0.10, 0.11, 0.12], '%.2f'),
    ('b', 'Velocity MSE', 'velocity', ost.BLUE, (0.10, 0.75), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], '%.1f'),
]


def main():
    d = json.loads(DATA.read_text())
    fig = ost.canvas(W, H)
    for k, (letter, ylab, key, col, ylim, yticks, fmt) in enumerate(PANELS):
        x0 = 0.64 + k * 2.88
        ax = ost.axes_in(fig, x0, 0.50, 2.12, 1.86)
        ost.letter(fig, x0 - 0.52, 0.10, letter)
        step = np.array(d[key]['step'])
        mean, q25, q75 = (np.array(d[key][s]) for s in ('mean', 'q25', 'q75'))
        ax.set_xlim(0.5, 15.5)
        ax.set_ylim(*ylim)
        ax.set_xticks(list(range(1, 16, 2)))
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        ax.fill_between(step, q25, q75, color=col, alpha=0.18, lw=0, zorder=1)
        ax.axhline(mean[0], color=ost.GREY, lw=0.8, ls=(0, (4, 2.5)), zorder=2)
        ax.plot(step, mean, color=col, lw=1.1, marker='o', ms=3.0, mfc=col, mec=col, mew=0.6, zorder=3)
        # endpoint values, placed inside the frame under the first and the last point
        ax.annotate('%.3f' % mean[0], xy=(step[0], mean[0]), xytext=(3, -6), textcoords='offset points', ha='left',
                    va='top', fontsize=6.0, color=ost.INK)
        ax.annotate('%.3f' % mean[-1], xy=(step[-1], mean[-1]), xytext=(-3, -6), textcoords='offset points',
                    ha='right', va='top', fontsize=6.0, color=ost.INK)
        ax.text(0.97, 0.96, 'n = 50 seed states', transform=ax.transAxes, ha='right', va='top', fontsize=6.0,
                color=ost.GREY)
        handles = [Line2D([], [], color=col, lw=1.1, marker='o', ms=3.0, mfc=col, mec=col, label='Mean'),
                   Patch(facecolor=col, alpha=0.18, edgecolor='none', label='IQR'),
                   Line2D([], [], color=ost.GREY, lw=0.8, ls=(0, (4, 2.5)), label='Step-1 level')]
        ost.legend(ax, handles, loc='upper left', anchor=(0.02, 0.98))
        ost.label(ax, 'Imagination horizon (steps)', ylab)
    ost.save(fig, str(OUT), str(VEC), dpi=600)


if __name__ == '__main__':
    main()
