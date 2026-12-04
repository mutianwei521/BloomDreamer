#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""panelstyle.py - drawing helpers for the card-style figures of the paper
(Figure 1, Figure 3 and the SI schematics S2, S3, S5, S6).

Everything is placed in top-down inches on a canvas of W x H inches.
Call new_canvas(W, H) first, draw with the helpers, then save().  Arial,
vector-friendly PDF (Type 42), mathtext in Arial."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Circle, Polygon,  # noqa: E402
                                Wedge, Arc, Ellipse, Rectangle)
from matplotlib.path import Path  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.it'] = 'Arial:bold:italic'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.bf'] = 'Arial:bold'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

INK, MUTED, LINE, GRID = '#1F2A37', '#66717F', '#D9DEE5', '#D9DEE5'
BLUE, GREEN, TEAL, VIOLET = '#2F80ED', '#27AE60', '#0EA5A0', '#8257F6'
CORAL, ORANGE, PURPLE, AMBER, NAVY = '#EB5757', '#F2994A', '#9B51E0', '#F4C542', '#1F3A5F'
VERM = '#E8590C'
GOLD = '#D9A400'
DARK = {'blue': '#1B5BB8', 'green': '#1B7E45', 'coral': '#B32D2D', 'amber': '#8A6400',
        'orange': '#B35C12', 'purple': '#6C2EB0', 'violet': '#5B3DC9', 'teal': '#0A7572',
        'verm': '#A8420A'}

W = H = 1.0
fig = ax = None


def new_canvas(w, h):
    global W, H, fig, ax
    W, H = w, h
    fig = plt.figure(figsize=(W, H), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    return fig, ax


def save(out_png, dpi=600, out_pdf=None):
    fig.savefig(out_png, dpi=dpi, facecolor='white')
    if out_pdf:
        fig.savefig(out_pdf, facecolor='white')
    print('saved', out_png)


def mix(c, k):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * k, g + (1 - g) * k, b + (1 - b) * k)


def PT(x, y):
    """top-down inches (y grows downwards) -> data coordinates"""
    return (x, H - y)


# ------------------------------------------------------------------ primitives
def rrect(x, y, w, h, r=0.1, fc='white', ec=LINE, lw=0.7, alpha=1.0, shadow=0, z=2):
    if shadow:
        for k, a in ((0.04, 0.045), (0.022, 0.05)):
            ax.add_patch(FancyBboxPatch((x + k, H - y - h - k), w, h, boxstyle='round,pad=0,rounding_size=%s' % r,
                                        fc='#1F2A37', ec='none', alpha=a, zorder=z - 0.2))
    p = FancyBboxPatch(PT(x, y + h), w, h, boxstyle='round,pad=0,rounding_size=%s' % r,
                       fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z)
    ax.add_patch(p)
    return p


def grad(patch, c0, c1, horizontal=False, z=None):
    """fill a FancyBboxPatch with a linear gradient (c0 -> c1)"""
    x0, y0, w, h = patch.get_x(), patch.get_y(), patch.get_width(), patch.get_height()
    n = 200
    t = np.linspace(0, 1, n)
    cols = np.array(to_rgb(c0))[None] * (1 - t)[:, None] + np.array(to_rgb(c1))[None] * t[:, None]
    arr = np.repeat(cols[None, :, :], n, axis=0) if horizontal else np.repeat(cols[::-1, None, :], n, axis=1)
    im = ax.imshow(arr, extent=(x0, x0 + w, y0, y0 + h), origin='lower', interpolation='bilinear',
                   zorder=z if z is not None else patch.get_zorder() + 0.01)
    im.set_clip_path(patch)
    return im


def radial(cx, cy, r, c_core, c_edge, clip=None, alpha=1.0, z=3):
    n = 120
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


def text(x, y, s, size=6.0, color=INK, weight='normal', ha='left', va='center', z=30, rot=0, halo=False,
         style='normal', lsp=1.2):
    t = ax.text(x, H - y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z,
                rotation=rot, fontstyle=style, linespacing=lsp)
    if halo:
        t.set_path_effects([pe.withStroke(linewidth=1.8, foreground='white')])
    return t


def arrow(p0, p1, color=INK, lw=1.3, dashed=False, ms=9, z=15, rad=0.0):
    a = FancyArrowPatch(PT(*p0), PT(*p1), arrowstyle='-|>', mutation_scale=ms, lw=lw, color=color, zorder=z,
                        linestyle=(0, (3, 2.2)) if dashed else '-', connectionstyle='arc3,rad=%s' % rad,
                        shrinkA=0, shrinkB=0, joinstyle='round', capstyle='round')
    ax.add_patch(a)
    return a


def route(pts, color=INK, lw=1.3, dashed=False, ms=9, r=0.12, z=15, head=True):
    """polyline with rounded corners; pts are top-down inches"""
    P = [PT(*p) for p in pts]
    verts, codes = [P[0]], [Path.MOVETO]
    for i in range(1, len(P) - 1):
        a, b, c = np.array(P[i - 1]), np.array(P[i]), np.array(P[i + 1])
        d1, d2 = b - a, c - b
        l1, l2 = np.hypot(*d1), np.hypot(*d2)
        rr = min(r, l1 / 2, l2 / 2)
        verts += [tuple(b - d1 / l1 * rr), tuple(b), tuple(b + d2 / l2 * rr)]
        codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    verts.append(P[-1])
    codes.append(Path.LINETO)
    a = FancyArrowPatch(path=Path(verts, codes), arrowstyle='-|>' if head else '-', mutation_scale=ms, lw=lw,
                        color=color, zorder=z, linestyle=(0, (3, 2.2)) if dashed else '-', capstyle='round', joinstyle='round')
    ax.add_patch(a)
    return a


def clipped(patch, fn):
    before = set(id(a) for a in ax.get_children())
    fn()
    for a in ax.get_children():
        if id(a) not in before and a is not patch and a.get_clip_path() is None:
            a.set_clip_path(patch)


def panel(x, y, w, h, letter, title, sub, accent, bg='white'):
    """white card with a soft shadow, accent bar, bold letter and title, muted subtitle"""
    rrect(x, y, w, h, r=0.16, fc=bg, shadow=1, z=1)
    ax.add_patch(FancyBboxPatch(PT(x + 0.14, y + 0.17), 0.05, 0.19, boxstyle='round,pad=0,rounding_size=0.022',
                                fc=accent, ec='none', zorder=6))
    text(x + 0.25, y + 0.165, letter, size=11, weight='bold')
    text(x + 0.45, y + 0.155, title, size=8.0, weight='bold')
    if sub:
        text(x + 0.45, y + 0.345, sub, size=6.2, color=MUTED)


def axes_in(x, y, w, h, grid=True):
    """transparent chart axes placed by inches, drawn above the overlay"""
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.set_facecolor('none')
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        a.spines[s].set_color('#8A94A3')
        a.spines[s].set_linewidth(0.6)
    a.tick_params(length=2.4, width=0.6, pad=1.5, labelsize=6.0, colors=INK)
    if grid:
        a.grid(axis='y', color=GRID, lw=0.5, zorder=0)
        a.set_axisbelow(True)
    return a


# --------------------------------------------------------------------- icons
def blob(cx, cy, r, seed, ring=GREEN, z=4, alpha=1.0, amp=1.0):
    """bloom patch; amp scales the irregularity of the outline (1 = default)"""
    rng = np.random.default_rng(seed)
    p1, p2 = rng.uniform(0, 6.28, 2)
    phi = np.linspace(0, 2 * np.pi, 220, endpoint=False)
    rr = r * (1 + amp * (0.16 * np.sin(3 * phi + p1) + 0.07 * np.sin(5 * phi + p2)))
    v = np.column_stack([cx + rr * np.cos(phi), H - cy + rr * np.sin(phi)])
    p = Polygon(v, closed=True, fc='none', ec='none', zorder=z)
    ax.add_patch(p)
    radial(cx, cy, r * 1.3, '#136F3D', '#DDF3D6', clip=p, z=z, alpha=alpha)
    ax.add_patch(Polygon(v, closed=True, fc='none', ec=ring, lw=0.9, zorder=z + 0.1, alpha=alpha))
    return v


def boat(x, y, heading, L=0.24, z=20, ghost=False):
    c, s = np.cos(heading), np.sin(heading)
    R = np.array([[c, -s], [s, c]])

    def T(pts):
        return (R @ np.asarray(pts).T).T + [x, H - y]

    def capsule(length, width, cy):
        r_, out = width / 2, []
        for a in np.linspace(-np.pi / 2, np.pi / 2, 12):
            out.append((length / 2 - r_ + r_ * np.cos(a), cy + r_ * np.sin(a)))
        for a in np.linspace(np.pi / 2, 3 * np.pi / 2, 12):
            out.append((-length / 2 + r_ + r_ * np.cos(a), cy + r_ * np.sin(a)))
        return out
    kw = dict(fc='white', ec=NAVY if not ghost else VIOLET, lw=0.7 if not ghost else 0.6, zorder=z,
              ls='-' if not ghost else (0, (1.6, 1.2)))
    for sy in (L * 0.23, -L * 0.23):
        ax.add_patch(Polygon(T(capsule(L, L * 0.17, sy)), closed=True, **kw))
    deck = [(-L * 0.16, -L * 0.17), (L * 0.20, -L * 0.17), (L * 0.20, L * 0.17), (-L * 0.16, L * 0.17)]
    ax.add_patch(Polygon(T(deck), closed=True, fc='#FFC93C' if not ghost else 'none', ec=kw['ec'], lw=kw['lw'], zorder=z, ls=kw['ls']))
    ax.add_patch(Circle(T([(0.02, 0)])[0], L * 0.085, fc=BLUE if not ghost else 'none', ec=kw['ec'], lw=0.5, zorder=z + 0.1))


def head_tri(x, y, ang, size=0.05, color=INK, z=25):
    d = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-d[1], d[0]])
    tip = np.array([x, H - y])
    a, b = tip - d * size * 1.7 + n * size * 0.8, tip - d * size * 1.7 - n * size * 0.8
    ax.add_patch(Polygon([tip, a, b], closed=True, fc=color, ec='none', zorder=z))


def icon_fan(cx, cy, s, color):
    ax_, ay_ = PT(cx - 0.12, cy)
    ax.add_patch(Wedge((ax_, ay_), s, -38, 38, fc=mix(color, 0.72), ec='none', zorder=20))
    for a in (-30, 0, 30):
        ax.plot([ax_, ax_ + s * 0.92 * np.cos(np.deg2rad(a))], [ay_, ay_ + s * 0.92 * np.sin(np.deg2rad(a))],
                color=color, lw=0.6, zorder=21)
    ax.add_patch(Arc((ax_, ay_), 2 * s, 2 * s, theta1=-38, theta2=38, color=color, lw=0.8, zorder=21))


def icon_vel(cx, cy, s, color):
    ox_, oy_ = cx - 0.02, cy + 0.04
    arrow((ox_, oy_), (ox_, cy - 0.085), color=color, lw=1.0, ms=6, z=21)
    arrow((ox_, oy_), (cx + 0.11, oy_), color=color, lw=1.0, ms=6, z=21)
    ax.add_patch(FancyArrowPatch(PT(ox_, cy - 0.05), PT(cx + 0.078, oy_), arrowstyle='-|>', mutation_scale=5.5,
                                 lw=0.6, color=color, connectionstyle='arc3,rad=-0.45', zorder=21))
    ax.add_patch(Circle(PT(ox_, oy_), 0.02, fc=color, ec='white', lw=0.5, zorder=22))


def icon_probe(cx, cy, s, color):
    x0, y0 = PT(cx, cy)
    ax.plot([x0 - 0.09, x0 - 0.09], [y0 + 0.07, y0 - 0.04], color=color, lw=1.0, zorder=21, solid_capstyle='round')
    ax.add_patch(Circle((x0 - 0.09, y0 - 0.055), 0.028, fc='white', ec=color, lw=0.8, zorder=22))
    ax.plot([x0 + 0.1, x0 + 0.1], [y0 + 0.08, y0 - 0.08], color=GREEN, lw=1.2, ls=(0, (1.5, 1.2)), zorder=21)
    arrow((cx - 0.055, cy - 0.03), (cx + 0.095, cy - 0.03), color=color, lw=0.6, ms=5, z=22)
    text(cx + 0.02, cy + 0.045, 'd', size=5.8, color=DARK['teal'], weight='bold', ha='center', z=23)


def icon_compass(cx, cy, s, color):
    x0, y0 = PT(cx, cy)
    ax.add_patch(Circle((x0, y0), s * 0.6, fc='white', ec=color, lw=0.8, zorder=21))
    L_ = s * 1.1
    ax.add_patch(Polygon([(x0, y0), (x0 + 0.02, y0 + L_), (x0 + 0.065, y0 + 0.065)], closed=True, fc=CORAL, ec='none', zorder=22))
    ax.add_patch(Polygon([(x0, y0), (x0 - 0.02, y0 - L_), (x0 - 0.065, y0 - 0.065)], closed=True, fc=color, ec='none', zorder=22))
    ax.add_patch(Circle((x0, y0), 0.012, fc=INK, ec='none', zorder=23))


def icon_snow(cx, cy, s, color, z=30):
    x0, y0 = PT(cx, cy)
    for a in (90, 150, 210):
        dx, dy = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
        ax.plot([x0 - dx * s, x0 + dx * s], [y0 - dy * s, y0 + dy * s], color=color, lw=0.8, zorder=z, solid_capstyle='round')
    ax.add_patch(Circle((x0, y0), 0.012, fc='white', ec=color, lw=0.6, zorder=z + 1))


def icon_gear(cx, cy, s, color, z=30):
    x0, y0 = PT(cx, cy)
    pts = []
    for k in range(16):
        a = np.deg2rad(k * 22.5)
        r_ = s if k % 2 == 0 else s * 0.74
        pts.append((x0 + r_ * np.cos(a), y0 + r_ * np.sin(a)))
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec='none', zorder=z))
    ax.add_patch(Circle((x0, y0), s * 0.36, fc='white', ec='none', zorder=z + 0.1))


def icon_anchor(cx, cy, s, color, z=30):
    x0, y0 = PT(cx, cy)
    ax.add_patch(Circle((x0, y0 + s * 0.75), s * 0.22, fc='none', ec=color, lw=1.0, zorder=z))
    ax.plot([x0, x0], [y0 + s * 0.5, y0 - s * 0.7], color=color, lw=1.0, zorder=z, solid_capstyle='round')
    ax.plot([x0 - s * 0.42, x0 + s * 0.42], [y0 + s * 0.2, y0 + s * 0.2], color=color, lw=1.0, zorder=z, solid_capstyle='round')
    ax.add_patch(Arc((x0, y0 - s * 0.15), s * 1.7, s * 1.5, theta1=200, theta2=340, color=color, lw=1.0, zorder=z))


def icon_bolt(cx, cy, s, color, z=30):
    x0, y0 = PT(cx, cy)
    pts = [(x0 + 0.02, y0 + s), (x0 - s * 0.55, y0 - 0.05), (x0 - 0.02, y0 - 0.05),
           (x0 - 0.07, y0 - s), (x0 + s * 0.55, y0 + 0.1), (x0 + 0.05, y0 + 0.1)]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec='none', zorder=z))


def icon_db(cx, cy, s, color, z=20):
    x0, y0 = PT(cx, cy)
    w, h = s * 1.0, s * 1.25
    ax.add_patch(Rectangle((x0 - w / 2, y0 - h / 2 + w * 0.17), w, h - w * 0.34, fc=mix(color, 0.75), ec='none', zorder=z))
    ax.add_patch(Ellipse((x0, y0 + h / 2 - w * 0.17), w, w * 0.34, fc=mix(color, 0.4), ec=color, lw=0.8, zorder=z + 0.2))
    ax.add_patch(Ellipse((x0, y0 - h / 2 + w * 0.17), w, w * 0.34, fc=mix(color, 0.75), ec=color, lw=0.8, zorder=z + 0.1))
    for dy in (-h * 0.12, h * 0.12):
        ax.add_patch(Arc((x0, y0 + dy), w, w * 0.34, theta1=180, theta2=360, color=color, lw=0.7, zorder=z + 0.2))
    for dx in (-w / 2, w / 2):
        ax.plot([x0 + dx, x0 + dx], [y0 - h / 2 + w * 0.17, y0 + h / 2 - w * 0.17], color=color, lw=0.8, zorder=z + 0.2)


def icon_prop(cx, cy, s, color, z=21):
    x0, y0 = PT(cx, cy)
    for a in (90, 210, 330):
        px, py = x0 + s * 0.27 * np.cos(np.deg2rad(a)), y0 + s * 0.27 * np.sin(np.deg2rad(a))
        ax.add_patch(Ellipse((px, py), s * 0.56, s * 0.17, angle=a, fc=color, ec='none', zorder=z))
    ax.add_patch(Circle((x0, y0), s * 0.13, fc='white', ec=color, lw=0.7, zorder=z + 0.1))


def icon_mlp(x, y, color, z=22):
    cy = y + 0.33
    cols = [(x + 0.03 + k * 0.105, n) for k, n in enumerate((3, 5, 5, 2))]
    pts = [[(cx, cy - 0.22 + (k + 0.5) * 0.44 / n) for k in range(n)] for cx, n in cols]
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [H - p[1], H - q[1]], color=color, lw=0.3, alpha=0.5, zorder=z)
    for col in pts:
        for p in col:
            ax.add_patch(Circle((p[0], H - p[1]), 0.018, fc=color, ec='white', lw=0.4, zorder=z + 0.1))


def icon_flag(cx, cy, s, color, z=30):
    x0, y0 = PT(cx, cy)
    ax.plot([x0 - s * 0.6, x0 - s * 0.6], [y0 + s, y0 - s], color=color, lw=1.0, zorder=z, solid_capstyle='round')
    ax.add_patch(Polygon([(x0 - s * 0.6, y0 + s), (x0 + s * 0.8, y0 + s * 0.6), (x0 - s * 0.6, y0 + s * 0.2)],
                         closed=True, fc=color, ec='none', zorder=z))


def icon_target(cx, cy, s, color, z=30):
    x0, y0 = PT(cx, cy)
    for k, a in ((1.0, 0.35), (0.62, 0.75)):
        ax.add_patch(Circle((x0, y0), s * k, fc=mix(color, 0.6), ec='none', alpha=a, zorder=z))
    ax.add_patch(Circle((x0, y0), s * 0.22, fc=color, ec='none', zorder=z + 1))


def icon_path(cx, cy, s, color, z=30):
    """dotted route with an arrow head"""
    th = np.linspace(0.9 * np.pi, -0.2 * np.pi, 40)
    ax.plot(cx + s * np.cos(th), H - cy + s * np.sin(th), color=color, lw=1.0, ls=(0, (1.2, 1.2)), zorder=z)
    a = th[-1]
    head_tri(cx + s * np.cos(a), cy - s * np.sin(a), np.deg2rad(-36), size=0.05, color=color, z=z + 1)


def pill(x, y, w, h, label, fc, tc='white', size=6.0, ec='none', weight='bold', lw=0.6):
    rrect(x, y, w, h, r=h / 2, fc=fc, ec=ec, lw=lw, z=20)
    text(x + w / 2, y + h / 2 + 0.004, label, size=size, color=tc, weight=weight, ha='center', z=21)


def diamond(cx, cy, w, h, lines, color, dark, size=6.2):
    """decision node; lines = list of strings"""
    pts = [(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon([PT(*p) for p in pts], closed=True, fc=mix(color, 0.86), ec=color, lw=0.8, zorder=18))
    text(cx, cy, '\n'.join(lines), size=size, color=dark, weight='bold', ha='center', z=22, lsp=1.25)
    return dict(top=(cx, cy - h / 2), bottom=(cx, cy + h / 2), left=(cx - w / 2, cy), right=(cx + w / 2, cy))


def node(x, y, w, h, title, sub=None, color=BLUE, icon=None, dark=None, size=6.2, align='center'):
    """flow-chart box: optional icon at the left, bold title, one or two muted subtitle lines
    (a newline in sub gives two lines and lifts the title)"""
    rrect(x, y, w, h, r=0.08, fc=mix(color, 0.92), ec=color, lw=0.8, z=18)
    tx = x + 0.10
    if icon:
        icon(x + 0.19, y + h / 2, 0.09, color)
        tx = x + 0.36
    if align == 'center':
        tx = x + w / 2 if not icon else x + 0.36 + (w - 0.46) / 2
        ha = 'center'
    else:
        ha = 'left'
    subs = sub.split('\n') if sub else []
    ty = y + h / 2 + (0.035 if len(subs) > 1 else 0.055 * len(subs))
    text(tx, ty, title, size=size, color=dark or INK, weight='bold', ha=ha, z=22)
    for k, off in enumerate((0.115, 0.195) if len(subs) > 1 else (0.135,)[:len(subs)]):
        text(tx, y + h / 2 + off, subs[k], size=size - 0.2, color=MUTED, ha=ha, z=22)
    return dict(top=(x + w / 2, y), bottom=(x + w / 2, y + h), left=(x, y + h / 2), right=(x + w, y + h / 2),
                cx=x + w / 2, cy=y + h / 2)


def tile(x, y, w, h, title, sub=None, color=BLUE, icon=None, dark=None, size=6.4, sub_size=5.6):
    """flow-chart tile with everything centred: icon on top, bold title, muted subtitle.
    h = 0.56 in fits icon, title and subtitle."""
    rrect(x, y, w, h, r=0.08, fc=mix(color, 0.92), ec=color, lw=0.8, z=18)
    cx = x + w / 2
    if icon:
        icon(cx, y + 0.15, 0.10, color)
    text(cx, y + h - (0.20 if sub else 0.115), title, size=size, color=dark or INK, weight='bold', ha='center', z=22)
    if sub:
        text(cx, y + h - 0.09, sub, size=sub_size, color=MUTED, ha='center', z=22)
    return dict(top=(cx, y), bottom=(cx, y + h), left=(x, y + h / 2), right=(x + w, y + h / 2), cx=cx, cy=y + h / 2)


def chip(x, y, w, h, color, dark, title, sub=None, icon=None, size=6.0):
    rrect(x, y, w, h, r=0.08, fc=mix(color, 0.9), ec=color, lw=0.7, z=18)
    tx = x + 0.1
    if icon:
        icon(x + 0.15, y + h / 2, 0.09, color)
        tx = x + 0.29
    text(tx, y + (h / 2 - 0.068 if sub else h / 2) + 0.004, title, size=size, color=dark, weight='bold', z=21)
    if sub:
        text(tx, y + h / 2 + 0.085, sub, size=size - 0.2, color=MUTED, z=21)


def orbit_icon(cx, cy, rho, color, seed, patch_at=(0, 0), patch_r=0.095, orbit_at=(0, 0), orbit_r=0.20):
    """bloom patch, dotted orbit and hull-heading arrows (tangent + rho spins per lap)"""
    blob(cx + patch_at[0], cy + patch_at[1], patch_r, seed)
    ocx, ocy = cx + orbit_at[0], cy + orbit_at[1]
    ax.add_patch(Circle(PT(ocx, ocy), orbit_r, fc='none', ec=MUTED, lw=0.5, ls=(0, (1, 1.4)), zorder=5))
    n, L = 36, 0.052
    for k in range(n):
        a = 2 * np.pi * k / n
        px, py = ocx + orbit_r * np.cos(a), ocy + orbit_r * np.sin(a)
        hdg = a + np.pi / 2 + rho * 2 * np.pi * k / n
        arrow((px - L * np.cos(hdg), py - L * np.sin(hdg)), (px + L * np.cos(hdg), py + L * np.sin(hdg)),
              color=color, lw=0.5, ms=4, z=8)
