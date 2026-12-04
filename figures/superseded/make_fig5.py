#!/usr/bin/env python3
"""make_fig5.py — Figure 5: continuation vs from-scratch retraining.
Data from the generation-11/12 experiment (project log)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

methods = ['gen11\n从头训练', 'gen12\n冠军续训']
data = {
    'Orbit laps': [0.7, 3.4],
    'Return per step': [-28.0, -6.3],
    'Path length (m)': [150, 491],
}
colors = ['#c0504d', '#4f81bd']
for ax, (k, v) in zip(axes, data.items()):
    bars = ax.bar(methods, v, color=colors, width=0.55,
                  edgecolor='white', linewidth=1.2)
    ax.set_title(k, fontsize=12)
    ax.grid(axis='y', alpha=0.3, ls='--')
    ax.spines[['top', 'right']].set_visible(False)
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f'{val:g}', ha='center', va='bottom', fontsize=11,
                fontweight='bold')
    if 'Return' in k:
        ax.set_ylim(-32, 2)
        ax.axhline(0, color='k', lw=0.8)

fig.suptitle('After reward-structure change: from-scratch training loses the '
             'boundary-hugging skill (gen11);\nlow-LR champion continuation '
             'preserves it while adding new behavior (gen12)', fontsize=12)
fig.tight_layout()
fig.savefig('/root/fig5_continuation.png', dpi=200)
print('saved')
