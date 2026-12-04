#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""originstyle.py - statistical panels in a plain Origin / journal style:
boxed frame, inward major and minor ticks, Arial text, framed legend.

The canvas is drawn at the final print width (5.68 in, the width at which SI
figures are inserted), so every point size in the scripts is a true print
size.  Nothing here is decorative: white background, black axes, no cards."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402

INK, GREY = '#000000', '#595959'
BLUE, GREEN, RED, ORANGE = '#1F4E9C', '#2E7D32', '#B22222', '#D9822B'
GREY_FILL = '#BFBFBF'
W = 5.68                                  # print width of an SI figure (in)


def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
        'font.size': 7,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.linewidth': 0.8,
        'legend.frameon': True,
        'legend.fancybox': False,
        'legend.framealpha': 1.0,
        'legend.edgecolor': INK,
        'legend.facecolor': 'white',
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic',
    })


def canvas(w, h):
    return plt.figure(figsize=(w, h), dpi=150)


def axes_in(fig, x, y, w, h):
    """axes placed by inches measured from the bottom-left corner of the canvas"""
    a = fig.add_axes([x / fig.get_figwidth(), y / fig.get_figheight(), w / fig.get_figwidth(), h / fig.get_figheight()])
    for s in ('top', 'right', 'bottom', 'left'):
        a.spines[s].set_visible(True)
        a.spines[s].set_color(INK)
        a.spines[s].set_linewidth(0.8)
    a.tick_params(axis='both', which='major', direction='in', top=True, right=True, length=3.2, width=0.7,
                  labelsize=7, pad=3, colors=INK)
    a.tick_params(axis='both', which='minor', direction='in', top=True, right=True, length=1.7, width=0.6, colors=INK)
    a.xaxis.set_minor_locator(AutoMinorLocator(2))
    a.yaxis.set_minor_locator(AutoMinorLocator(2))
    a.set_facecolor('white')
    return a


def label(a, xlabel=None, ylabel=None, size=7.0):
    if xlabel:
        a.set_xlabel(xlabel, fontsize=size, labelpad=3.5, color=INK)
    if ylabel:
        a.set_ylabel(ylabel, fontsize=size, labelpad=4.0, color=INK)


def legend(ax_or_fig, handles, loc='upper left', size=6.0, anchor=None, ncol=1, **kw):
    """framed legend with a plain black border, as in Origin"""
    lg = ax_or_fig.legend(handles=handles, loc=loc, fontsize=size, ncol=ncol, frameon=True, fancybox=False,
                          edgecolor=INK, facecolor='white', framealpha=1.0, borderpad=0.45, labelspacing=0.3,
                          handlelength=1.8, handletextpad=0.55, borderaxespad=0.3, **kw)
    if anchor is not None:
        lg.set_bbox_to_anchor(anchor)
    lg.get_frame().set_linewidth(0.6)
    lg.get_frame().set_boxstyle('square', pad=0)
    return lg


def letter(fig, x, y, s):
    """bold lowercase panel letter, placed by inches from the top-left corner"""
    fig.text(x / fig.get_figwidth(), 1 - y / fig.get_figheight(), s, fontsize=8, fontweight='bold', ha='left',
             va='center', color=INK)


def save(fig, out_png, vec_stem, dpi=600):
    """PNG preview / raster for the manuscript, editable vector copies (PDF, SVG)"""
    fig.savefig(out_png, dpi=dpi, facecolor='white')
    fig.savefig(vec_stem + '.pdf', facecolor='white')
    fig.savefig(vec_stem + '.svg', facecolor='white')
    plt.close(fig)
    print('saved', out_png, '+ .pdf / .svg')
