#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_fig3_design_v4.py - Figure 3, frameless layout of v3, no grey text.

Same drawing as make_fig3_design_v3.py: the panels have no card, no shadow
and no coloured bar in front of the letters, and the two zoom insets have no
outline or fill.  Every secondary label is near-black (v3: grey) and every
font is pinned to Arial, mathtext included.

(a) Closure reward.  A sparse per-lap bonus (+500 once per ~700 steps) is
    invisible inside the 15-step imagination window, whereas the dense
    angular-progress reward (+2.0*|dtheta| per step, ~+0.013/step) is present
    in every window.  Same schematic as before, with zoom call-outs showing
    what the actor imagines.
(b) Heading observation channels.  Hull self-rotations per orbital lap
    (26.0 without heading, 1.0 with a reward penalty only, 1.4 with heading
    channels; per-step return underneath), log-scale lollipop chart under
    small orbit schematics (arrows = hull heading along the orbit).

    python -I make_fig3_design_v4.py out.png [dpi] [out.pdf] [out.svg]
Draws at final size (6.75 x 3.14 in), Arial, smallest label 5.8 pt.  Panel a is a
schematic of the two reward shapes, not a measured trace."""
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Circle, Polygon  # noqa: F401,E402
from matplotlib.colors import to_rgb  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
                     'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                     'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold'})
DEFAULT_DPI = 600                      # raster export resolution

W, H = 6.75, 3.14
INK, MUTED, GRID = '#1F2A37', '#66717F', '#D9DEE5'
BLUE, GREEN = '#2F80ED', '#27AE60'
CORAL, ORANGE, AMBER = '#EB5757', '#F2994A', '#F4C542'
VERM = '#E8590C'
GOLD = '#D9A400'
DARK = {'blue': '#1B5BB8', 'green': '#1B7E45', 'coral': '#B32D2D', 'orange': '#B35C12',
        'amber': '#8A6400', 'verm': '#A8420A'}

LAP, T = 700, 1400                 # steps per lap (~58 s at 12 Hz), two laps
W0, W1 = 300, 315                  # imagination window shown
t = np.arange(T + 1)
sparse = np.zeros_like(t, dtype=float)
sparse[LAP] = sparse[T] = 500.0
dense = 0.013 * (1 + 0.20 * np.sin(2 * np.pi * t / LAP * 2 + 0.6)) \
    * (1 + 0.05 * np.sin(2 * np.pi * t / 41))

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')


def mix(c, k):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * k, g + (1 - g) * k, b + (1 - b) * k)


def PT(x, y):
    """top-down inches (y grows downwards) -> data coordinates"""
    return (x, H - y)


def rrect(x, y, w, h, r=0.1, fc='white', ec='none', lw=0.0, alpha=1.0, z=2):
    from matplotlib.patches import FancyBboxPatch
    p = FancyBboxPatch(PT(x, y + h), w, h, boxstyle='round,pad=0,rounding_size=%s' % r,
                       fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z)
    ax.add_patch(p)
    return p


def radial(cx, cy, r, c_core, c_edge, clip=None, alpha=1.0, z=3):
    n = 100
    xs = np.linspace(cx - r, cx + r, n)
    ys = np.linspace(H - cy - r, H - cy + r, n)
    X, Yg = np.meshgrid(xs, ys)
    d = np.clip(np.hypot(X - cx, Yg - (H - cy)) / r, 0, 1)[..., None]
    arr = np.array(to_rgb(c_core))[None, None] * (1 - d) + np.array(to_rgb(c_edge))[None, None] * d
    im = ax.imshow(arr, extent=(cx - r, cx + r, H - cy - r, H - cy + r), origin='lower',
                   interpolation='bilinear', zorder=z, alpha=alpha)
    if clip is not None:
        im.set_clip_path(clip)
    return im


def text(x, y, s, size=6.0, color=INK, weight='normal', ha='left', va='center', z=30, style='normal'):
    return ax.text(x, H - y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, fontstyle=style)


def arrow(p0, p1, color=INK, lw=1.0, ms=6, z=15):
    a = FancyArrowPatch(PT(*p0), PT(*p1), arrowstyle='-|>', mutation_scale=ms, lw=lw, color=color, zorder=z,
                        shrinkA=0, shrinkB=0, joinstyle='round', capstyle='round')
    ax.add_patch(a)
    return a


def panel(x, letter, title, sub):
    """panel heading on the plain page: bold letter, bold title, muted subtitle"""
    text(x, 0.155, letter, size=10, weight='bold')
    text(x + 0.20, 0.15, title, size=8.0, weight='bold')
    text(x, 0.345, sub, size=6.2, color=INK)


def blob(cx, cy, r, seed, ring=GREEN, z=4):
    rng = np.random.default_rng(seed)
    p1, p2 = rng.uniform(0, 6.28, 2)
    phi = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    rr = r * (1 + 0.16 * np.sin(3 * phi + p1) + 0.07 * np.sin(5 * phi + p2))
    v = np.column_stack([cx + rr * np.cos(phi), H - cy + rr * np.sin(phi)])
    p = Polygon(v, closed=True, fc='none', ec='none', zorder=z)
    ax.add_patch(p)
    radial(cx, cy, r * 1.3, '#136F3D', '#DDF3D6', clip=p, z=z)
    ax.add_patch(Polygon(v, closed=True, fc='none', ec=ring, lw=0.7, zorder=z + 0.1))


def axes_in(x, y, w, h):
    """transparent chart axes placed by inches, drawn above the overlay"""
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.set_facecolor('none')
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        a.spines[s].set_color('#8A94A3')
        a.spines[s].set_linewidth(0.6)
    a.tick_params(length=2.4, width=0.6, pad=1.5, labelsize=5.8, colors=INK)
    a.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    a.set_axisbelow(True)
    return a


def orbit_icon(cx, cy, rho, color, seed, patch_at=(0, 0), patch_r=0.095, orbit_at=(0, 0), orbit_r=0.20):
    """bloom patch, dotted orbit and hull-heading arrows (tangent + rho spins per lap)"""
    blob(cx + patch_at[0], cy + patch_at[1], patch_r, seed)
    ocx, ocy = cx + orbit_at[0], cy + orbit_at[1]
    ax.add_patch(Circle(PT(ocx, ocy), orbit_r, fc='none', ec=MUTED, lw=0.5, ls=(0, (1, 1.4)), zorder=5))
    n, L = 36, 0.052
    for k in range(n):
        a = 2 * np.pi * k / n
        px, py = ocx + orbit_r * np.cos(a), ocy + orbit_r * np.sin(a)
        hdg = a + np.pi / 2 + rho * 2 * np.pi * k / n          # top-down heading angle
        arrow((px - L * np.cos(hdg), py - L * np.sin(hdg)), (px + L * np.cos(hdg), py + L * np.sin(hdg)),
              color=color, lw=0.5, ms=4, z=8)


# ================================================================ panel a: REWARD
panel(0.08, 'a', 'Closure reward: per-lap bonus vs. per-step progress',
      'Schematic \u00b7 imagination horizon = 15 steps')

CX0, CW, RH = 0.66, 1.64, 0.70          # chart: left edge, width, row height
R1, R2 = 0.80, 1.88                     # row tops (sparse, dense)
IX0, IW = 2.68, 1.13                    # zoom insets
XB = CX0 + W1 / T * CW                  # right edge of the 15-step band
XC = CX0 + (W0 + W1) / 2 / T * CW       # band centre


def inset_baseline(yb, color=GRID):
    ax.plot([IX0 + 0.15, IX0 + IW - 0.15], [H - yb] * 2, color=color, lw=0.7, zorder=5, solid_capstyle='butt')
    for xx, lab in ((IX0 + 0.15, '0'), (IX0 + IW - 0.15, '15')):
        text(xx, yb + 0.10, lab, size=5.8, color=INK, ha='center')


a1 = axes_in(CX0, R1, CW, RH)
a1.set_xlim(0, T)
a1.set_ylim(0, 700)
a1.set_yticks([0, 250, 500])
a1.set_xticks([0, LAP, T])
a1.set_xticks([350, 1050], minor=True)
a1.tick_params(labelbottom=False)
a1.axvspan(W0, W1, color=AMBER, lw=0, zorder=2)
a1.vlines([LAP, T], 0, 500, color=VERM, lw=1.3, zorder=3)
a1.plot([LAP, T], [500, 500], 'o', color=VERM, ms=3.6, mec='white', mew=0.5, zorder=4)
a1.annotate('', xy=(T - 25, 540), xytext=(LAP + 25, 540),
            arrowprops=dict(arrowstyle='<->', color=MUTED, lw=0.6, shrinkA=0, shrinkB=0))
a1.text(1.5 * LAP, 605, '1 lap \u2248 700 steps', ha='center', va='center', fontsize=6.0, color=INK)
text(CX0, 0.70, 'Sparse \u00b7 +500 per completed lap', size=6.2, weight='bold', color=DARK['verm'])

a2 = axes_in(CX0, R2, CW, RH)
a2.set_xlim(0, T)
a2.set_ylim(0, 0.028)
a2.set_yticks([0, 0.01, 0.02])
a2.set_yticklabels(['0', '0.01', '0.02'])
a2.set_xticks([0, LAP, T])
a2.set_xticks([350, 1050], minor=True)
a2.axvspan(W0, W1, color=AMBER, lw=0, zorder=2)
a2.fill_between(t, 0, dense, color=BLUE, alpha=0.22, lw=0, zorder=1)
a2.plot(t, dense, color=BLUE, lw=0.9, zorder=3)
text(CX0, 1.78, 'Dense \u00b7 +2.0\u00b7|\u0394\u03b8| per step', size=6.2, weight='bold', color=DARK['blue'])
text(CX0 + CW, 2.82, 'Mission step (12 Hz)', size=6.0, ha='right')
# the band itself, named once under the axis
ax.plot([XC, XC], [H - R2 - RH, H - 2.72], color=GOLD, lw=0.6, ls=(0, (1.2, 1.2)), zorder=6)
text(XC, 2.82, '15-step window', size=6.0, weight='bold', color=DARK['amber'], ha='center')

# zoom insets: what one 15-step window contains (linked to the amber band by colour)
IXC = IX0 + IW / 2
text(IXC, 0.70, 'Inside the 15-step window', size=6.0, color=DARK['amber'], ha='center', weight='bold')
yb = 1.30
inset_baseline(yb, VERM)
text(IXC, 0.99, 'no reward\nin any window', size=6.4, weight='bold', color=DARK['verm'], ha='center')

yb = 2.38
inset_baseline(yb)
m = (t >= W0) & (t <= W1)
xs = IX0 + 0.15 + (t[m] - W0) / (W1 - W0) * (IW - 0.30)
ys = yb - dense[m] / 0.013 * 0.20
ax.add_patch(Polygon([(xs[0], H - yb)] + [(x, H - y) for x, y in zip(xs, ys)] + [(xs[-1], H - yb)],
                     closed=True, fc=BLUE, alpha=0.22, ec='none', zorder=5))
ax.plot(xs, H - ys, color=BLUE, lw=1.4, zorder=6, solid_capstyle='round')
text(IXC, 1.98, '\u2248 +0.013 per step\nin every window', size=6.4, weight='bold', color=DARK['blue'], ha='center')
text(IXC, 2.72, 'Imagination step', size=6.0, color=INK, ha='center')

# ============================================================== panel b: HEADING
panel(4.36, 'b', 'Heading observation channel', 'Hull rotations per lap (log scale)')
cats = ['Without\nheading', 'With reward\npenalty only', 'With heading\nchannels']
rots = [26.0, 1.0, 1.4]
rets = ['\u221230 / step', '\u221225 / step', '\u22122.1 / step']
cols = [CORAL, ORANGE, GREEN]
darks = [DARK['coral'], DARK['orange'], DARK['green']]
BX, BW = 4.77, 1.80                    # chart box
CX = [BX + BW * (k + 0.5) / 3 for k in range(3)]

# one tint per condition: orbit schematic and the measured ratio
for k, cx in enumerate(CX):
    rrect(cx - 0.28, 0.76, 0.56, 0.88, r=0.08, fc=mix(cols[k], 0.92), z=2)
orbit_icon(CX[0], 1.00, rots[0], cols[0], seed=3)
orbit_icon(CX[1], 1.00, rots[1], cols[1], seed=5, patch_at=(-0.17, -0.12), patch_r=0.06,
           orbit_at=(0.05, 0.05), orbit_r=0.165)       # spins no more, but the orbit leaves the patch
orbit_icon(CX[2], 1.00, rots[2], cols[2], seed=7)
for cx, r, c in zip(CX, rots, darks):
    text(cx, 1.475, '%.1f\u00d7' % r, size=8.5, weight='bold', color=c, ha='center')

ab = axes_in(BX, 1.76, BW, 0.80)
ab.set_xscale('linear')
ab.set_yscale('log')
ab.set_xlim(-0.5, 2.5)
ab.set_ylim(0.5, 60)
ab.set_yticks([1, 2, 5, 10, 20, 50])
ab.set_yticklabels(['1', '2', '5', '10', '20', '50'])
ab.yaxis.set_minor_locator(mticker.NullLocator())
ab.set_xticks([0, 1, 2])
ab.set_xticklabels(cats, fontsize=6.0)
ab.tick_params(axis='x', length=0, pad=3)
ab.axhline(1.0, color=GREEN, ls=(0, (3, 2)), lw=0.9, zorder=2)
ab.plot([1.22, 1.42], [40, 40], color=GREEN, ls=(0, (3, 2)), lw=0.9, zorder=2)
ab.text(1.46, 40, 'physical ideal\n(1.0)', ha='left', va='center', fontsize=5.8, color=DARK['green'], linespacing=1.15)
for k, (r, c) in enumerate(zip(rots, cols)):
    ab.plot([k, k], [0.5, r], color=c, lw=1.2, zorder=3, solid_capstyle='round')
    ab.plot(k, r, 'o', color=c, ms=6.5, mec='white', mew=0.8, zorder=4)
for cx, s in zip(CX, rets):
    text(cx, 2.85, s, size=5.8, color=INK, ha='center')
text(CX[1], 3.0, 'Per-step return', size=6.0, color=INK, ha='center')

if __name__ == '__main__':
    out = sys.argv[1]
    dpi = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DPI
    fig.savefig(out, dpi=dpi, facecolor='white')
    if len(sys.argv) > 3:
        fig.savefig(sys.argv[3], facecolor='white')
    if len(sys.argv) > 4:
        fig.savefig(sys.argv[4], facecolor='white')
    print('saved', out)
