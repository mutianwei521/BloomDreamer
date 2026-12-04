#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_fig1_architecture_v3.py - Figure 1 (BloomDreamer at a glance), version 3.

Story in one loop:  a SENSE (lake scene + observation vector)  ->  b MODEL
(dual-RSSM world model -> joint latent)  ->  c ACT (actor -> thrusters ->
back to the boat), with d DREAM (15-step imagination training) underneath.
Real-time flow is solid ink, training-only flow is dashed violet.

    python -I make_fig1_architecture_v3.py out.png [dpi] [out.pdf] [out.svg]
Draws at final size (6.75 x 7.70 in), Arial, smallest label 5.8 pt.
Version 3 = the version-2 drawing with no grey text (every secondary label is
near-black) and every font pinned to Arial, mathtext included."""
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Circle, Polygon,  # noqa: E402
                                Wedge, Arc, Ellipse, Rectangle)
from matplotlib.path import Path  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial'],
                     'mathtext.fontset': 'custom', 'mathtext.it': 'Arial:bold:italic', 'mathtext.rm': 'Arial',
                     'mathtext.bf': 'Arial:bold', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})

DEFAULT_DPI = 600                     # raster export resolution
W, H = 6.75, 7.70
INK, MUTED, LINE = '#1F2A37', '#66717F', '#D9DEE5'
BLUE, GREEN, TEAL, VIOLET = '#2F80ED', '#27AE60', '#0EA5A0', '#8257F6'
CORAL, ORANGE, PURPLE, AMBER, NAVY = '#EB5757', '#F2994A', '#9B51E0', '#F4C542', '#1F3A5F'
DARK = {'blue': '#1B5BB8', 'green': '#1B7E45', 'coral': '#B32D2D', 'amber': '#8A6400',
        'orange': '#B35C12', 'purple': '#6C2EB0', 'violet': '#5B3DC9', 'teal': '#0A7572'}

matplotlib.rcParams['figure.dpi'] = 150   # screen canvas only; the exports use DEFAULT_DPI
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')


def mix(c, t):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t)


def PT(x, y):
    """top-down inches (y grows downwards) -> data coordinates"""
    return (x, H - y)


# ------------------------------------------------------------------ primitives
def rrect(x, y, w, h, r=0.1, fc='white', ec=LINE, lw=0.7, alpha=1.0, shadow=0, z=2, ls='-'):
    if shadow:
        for k, a in ((0.04, 0.045), (0.022, 0.05)):
            ax.add_patch(FancyBboxPatch((x + k, H - y - h - k), w, h, boxstyle='round,pad=0,rounding_size=%s' % r,
                                        fc='#1F2A37', ec='none', alpha=a, zorder=z - 0.2))
    p = FancyBboxPatch(PT(x, y + h), w, h, boxstyle='round,pad=0,rounding_size=%s' % r,
                       fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z, linestyle=ls)
    ax.add_patch(p)
    return p


def grad(patch, c0, c1, horizontal=False, z=None):
    """fill a FancyBboxPatch with a linear gradient (c0 -> c1, top->bottom or left->right)"""
    x0, y0, w, h = patch.get_x(), patch.get_y(), patch.get_width(), patch.get_height()
    n = 200
    t = np.linspace(0, 1, n)
    cols = np.array(to_rgb(c0))[None] * (1 - t)[:, None] + np.array(to_rgb(c1))[None] * t[:, None]
    if horizontal:
        arr = np.repeat(cols[None, :, :], n, axis=0)
    else:
        arr = np.repeat(cols[::-1, None, :], n, axis=1)       # origin lower: first row = bottom = c1
    im = ax.imshow(arr, extent=(x0, x0 + w, y0, y0 + h), origin='lower', interpolation='bilinear',
                   zorder=z if z is not None else patch.get_zorder() + 0.01)
    im.set_clip_path(patch)
    return im


def radial(cx, cy, r, c_core, c_edge, clip=None, alpha=1.0, z=3):
    n = 140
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


def text(x, y, s, size=6.0, color=INK, weight='normal', ha='left', va='center', z=30, rot=0, halo=False, style='normal'):
    t = ax.text(x, H - y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z,
                rotation=rot, fontstyle=style)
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
    rrect(x, y, w, h, r=0.16, fc=bg, shadow=1, z=1)
    ax.add_patch(FancyBboxPatch(PT(x + 0.14, y + 0.17), 0.05, 0.19, boxstyle='round,pad=0,rounding_size=0.022',
                                fc=accent, ec='none', zorder=6))
    text(x + 0.25, y + 0.165, letter, size=11, weight='bold')
    text(x + 0.45, y + 0.155, title, size=8.0, weight='bold')
    text(x + 0.45, y + 0.345, sub, size=6.2, color=INK)


# --------------------------------------------------------------------- icons
def blob(cx, cy, r, seed, ring=GREEN, z=4, alpha=1.0):
    rng = np.random.default_rng(seed)
    p1, p2 = rng.uniform(0, 6.28, 2)
    phi = np.linspace(0, 2 * np.pi, 220, endpoint=False)
    rr = r * (1 + 0.16 * np.sin(3 * phi + p1) + 0.07 * np.sin(5 * phi + p2))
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


def fan(o, heading_deg, R, polys, color=GREEN, z=6, step=6, arc=1.0):
    """270-degree lidar: beams stop at the first bloom boundary they hit"""
    ox, oy = PT(*o)
    ax.add_patch(Wedge((ox, oy), arc, heading_deg - 135, heading_deg + 135, fc=color, alpha=0.10, ec='none', zorder=z))
    ax.add_patch(Arc((ox, oy), 2 * arc, 2 * arc, theta1=heading_deg - 135, theta2=heading_deg + 135, color=color, lw=0.6, zorder=z))
    for a in np.arange(heading_deg - 135, heading_deg + 135.01, step):
        d = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        best, hit = None, False
        for v in polys:
            p, q = v, np.roll(v, -1, axis=0)
            e = q - p
            den = d[0] * e[:, 1] - d[1] * e[:, 0]
            with np.errstate(divide='ignore', invalid='ignore'):
                t = ((p[:, 0] - ox) * e[:, 1] - (p[:, 1] - oy) * e[:, 0]) / den
                u = ((p[:, 0] - ox) * d[1] - (p[:, 1] - oy) * d[0]) / den
            good = (np.abs(den) > 1e-12) & (t > 1e-6) & (u >= 0) & (u <= 1)
            if good.any():
                tt = t[good].min()
                if best is None or tt < best:
                    best, hit = tt, True
        end = R if best is None else min(R, best)
        px, py = ox + d[0] * end, oy + d[1] * end
        if hit and best < R:
            ax.plot([ox, px], [oy, py], color=DARK['green'], lw=0.5, alpha=0.85, zorder=z + 0.2, solid_capstyle='round')
            ax.add_patch(Circle((px, py), 0.012, fc=DARK['green'], ec='white', lw=0.3, zorder=z + 0.3))
        else:
            ax.plot([ox, px], [oy, py], color=color, lw=0.3, alpha=0.28, zorder=z)


def head_tri(x, y, ang, size=0.05, color=INK, z=25):
    """arrowhead with its tip at top-down (x, y), pointing at data angle ang (radians)"""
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
    """surge, sway and yaw arrows from one origin (s kept for the common icon signature)"""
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


def pill(x, y, w, h, label, fc, tc='white', size=6.0, ec='none', weight='bold', lw=0.6):
    rrect(x, y, w, h, r=h / 2, fc=fc, ec=ec, lw=lw, z=20)
    text(x + w / 2, y + h / 2 + 0.004, label, size=size, color=tc, weight=weight, ha='center', z=21)


def model_box(x, y, color, title, status, kind, dark):
    """RSSM cell: recurrent icon, name, and its training status"""
    rrect(x, y, 1.15, 0.52, r=0.09, fc=mix(color, 0.88), ec=color, lw=0.8, z=18)
    gx, gy = x + 0.17, y + 0.27
    x0, y0 = PT(gx, gy)
    ax.add_patch(Arc((x0, y0), 0.24, 0.24, theta1=35, theta2=335, color=color, lw=1.0, zorder=20))
    head_tri(gx + 0.12 * np.cos(np.deg2rad(335)), gy - 0.12 * np.sin(np.deg2rad(335)), np.deg2rad(65), size=0.035, color=color, z=21)
    text(x + 0.36, y + 0.16, title, size=5.9, color=dark, weight='bold', z=21)
    (icon_snow if kind == 'snow' else icon_gear)(x + 0.41, y + 0.36, 0.05, color)
    text(x + 0.48, y + 0.36, status, size=5.8, color=color, weight='bold', z=21)


def sphere(cx, cy, r, color, dark):
    """stochastic state: solid = posterior sample, dashed ring = prior"""
    disc = Circle(PT(cx, cy), r, fc='none', ec=color, lw=1.0, zorder=20)
    ax.add_patch(disc)
    radial(cx, cy, r, '#FFFFFF', mix(color, 0.25), clip=disc, z=19)
    ax.add_patch(Circle(PT(cx, cy), r + 0.045, fc='none', ec=color, lw=0.7, ls=(0, (1.6, 1.3)), zorder=19.5))
    text(cx, cy + 0.004, '30-d', size=5.8, color=dark, weight='bold', ha='center', z=22)


def chip(x, y, w, h, color, dark, title, sub=None, icon=None):
    rrect(x, y, w, h, r=0.08, fc=mix(color, 0.9), ec=color, lw=0.7, z=18)
    tx = x + 0.1
    if icon:
        icon(x + 0.15, y + h / 2)
        tx = x + 0.29
    text(tx, y + (h / 2 - 0.068 if sub else h / 2) + 0.004, title, size=6.0, color=dark, weight='bold', z=21)
    if sub:
        text(tx, y + h / 2 + 0.085, sub, size=5.8, color=INK, z=21)


# ================================================================ panel a: SENSE
PA = dict(x=0.2, y=0.2, w=6.15, h=2.135)
panel(PA['x'], PA['y'], PA['w'], PA['h'], 'a', 'Sense: a USV encircles a cyanobacterial bloom',
      'Lake Madine shoreline in Gazebo/VRX \u00b7 twin-thruster WAM-V \u00b7 12 Hz', GREEN)
# key to the two kinds of arrow, in the free right half of the panel a header
ax.plot([3.72, 3.98], [H - 0.36] * 2, color=INK, lw=1.4, zorder=20, solid_capstyle='round')
text(4.05, 0.36, 'real-time loop', size=5.8, color=INK, z=22)
ax.plot([4.80, 5.06], [H - 0.36] * 2, color=VIOLET, lw=1.2, ls=(0, (3, 2.2)), zorder=20)
text(5.13, 0.36, 'training only (imagination)', size=5.8, color=INK, z=22)

sx, sy, sw, sh = 0.4, 0.7, 3.2, 1.535
scene = rrect(sx, sy, sw, sh, r=0.12, fc='#EAF6FA', ec='#BFD9E3', lw=0.6, z=2)
cx, cy = sx + 2.05, sy + 0.86          # bloom centre
rx, ry = 0.70, 0.52                    # orbit
bx, by = cx - rx, cy                   # boat


def draw_scene():
    grad(scene, '#F4FBFD', '#CFE8F1')
    ax.add_patch(Circle(PT(sx - 0.05, sy + sh + 0.40), 0.92, fc='#EADFC8', ec='#B9A98A', lw=0.8, zorder=3))
    polys = [blob(sx + 0.95, sy + 0.56, 0.17, 3), blob(sx + 1.1, sy + 1.38, 0.10, 5), blob(cx, cy, 0.31, 1, z=4.2)]
    ax.add_patch(Ellipse(PT(cx, cy), 2 * rx + 0.07, 2 * ry + 0.07, fc='none', ec=INK, lw=0.6, ls=(0, (2.2, 1.5)), zorder=9))
    n = 260
    phi = np.linspace(2 * np.pi, 0, n)
    pts = np.column_stack([cx + rx * np.cos(phi), H - cy + ry * np.sin(phi)])
    segs = np.stack([pts[:-1], pts[1:]], 1)
    t = np.linspace(0, 1, n - 1)
    col = np.array(to_rgb('#2B5FD9'))[None] * (1 - t)[:, None] + np.array(to_rgb('#FF8A3D'))[None] * t[:, None]
    ax.add_collection(LineCollection(segs, colors='white', linewidths=3.6, alpha=0.9, zorder=9.5, capstyle='round'))
    ax.add_collection(LineCollection(segs, colors=col, linewidths=1.9, zorder=10, capstyle='round'))
    for a in (200, 20):                # clockwise, like the boat heading on the left side
        x, y = cx + rx * np.cos(np.deg2rad(a)), cy - ry * np.sin(np.deg2rad(a))
        head_tri(x, y, np.deg2rad(a - 90), size=0.05, color='#E8590C', z=11)
    fan((bx, by), 90, 1.0, polys, z=6, arc=1.14)
    boat(bx, by, np.pi / 2, L=0.28, z=20)


clipped(scene, draw_scene)
ax.annotate('USV', PT(bx - 0.17, by), xytext=PT(sx + 0.9, cy), fontsize=6.0, color=INK, fontweight='bold',
            ha='center', va='center', zorder=27, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.5, shrinkA=2, shrinkB=1))
ax.annotate('270\u00b0 bloom lidar, 20 m', PT(bx + 0.60, by - 0.62), xytext=PT(sx + 1.05, sy + 0.30), fontsize=6.0,
            color=DARK['green'], fontweight='bold', ha='center', va='center', zorder=27,
            arrowprops=dict(arrowstyle='-', color=DARK['green'], lw=0.5, shrinkA=2, shrinkB=2))
text(cx, cy - 0.055, 'bloom patch', size=6.0, color='white', weight='bold', ha='center', z=26)
text(cx, cy + 0.075, 'c \u2265 0.5', size=6.0, color='white', weight='bold', ha='center', z=26)
text(cx - 0.35, sy + 1.465, 'trajectory', size=6.0, color='#C2410C', weight='bold', ha='center', halo=True, z=26)
text(sx + 3.0, cy, 'convex\nhull', size=6.0, color=INK, ha='center', halo=True, z=26)
rrect(sx + 1.98, sy + 0.07, 1.14, 0.2, r=0.1, fc=mix(GREEN, 0.86), ec='none', z=25)
text(sx + 2.55, sy + 0.17, '68% hull containment', size=6.0, color=DARK['green'], weight='bold', ha='center', z=26)

# observation vector
ox, oy, ow, oh = 3.95, 0.7, 2.2, 1.535
arrow((sx + sw, oy + oh / 2), (ox, oy + oh / 2), color=GREEN, lw=1.4, ms=9, z=26)
rrect(ox, oy, ow, oh, r=0.12, fc='white', ec=LINE, lw=0.6, z=2)
text(ox + 0.12, oy + 0.13, 'Observation $o_t$', size=7.4, weight='bold', z=26)
pill(ox + 1.5, oy + 0.03, 0.6, 0.2, '547-d', INK, size=6.4)
text(ox + 0.12, oy + 0.35, 'perceptual stream \u00b7 544-d', size=6.0, color=DARK['green'], weight='bold', z=26)
rows = [(icon_fan, 'Bloom lidar (541 ranges)', '541', GREEN),
        (icon_probe, 'Signed boundary distance', '1', TEAL),
        (icon_compass, 'Heading (sin \u03c8, cos \u03c8)', '2', VIOLET)]
for k, (ic, name, dim, col) in enumerate(rows):
    yy = oy + 0.44 + k * 0.235
    rrect(ox + 0.08, yy, ow - 0.16, 0.2, r=0.07, fc=mix(col, 0.9), ec='none', z=19)
    ic(ox + 0.27, yy + 0.10, 0.078, col)
    text(ox + 0.47, yy + 0.105, name, size=6.2, weight='bold', z=22)
    pill(ox + ow - 0.5, yy + 0.01, 0.38, 0.18, dim, col, size=6.0)
text(ox + 0.12, oy + 1.17, 'proprioceptive stream \u00b7 3-d', size=6.0, color=DARK['blue'], weight='bold', z=26)
yy = oy + 1.235
rrect(ox + 0.08, yy, ow - 0.16, 0.2, r=0.07, fc=mix(BLUE, 0.9), ec='none', z=19)
icon_vel(ox + 0.27, yy + 0.10, 0.078, BLUE)
text(ox + 0.47, yy + 0.105, 'Body velocity (noisy)', size=6.2, weight='bold', z=22)
pill(ox + ow - 0.5, yy + 0.01, 0.38, 0.18, '3', BLUE, size=6.0)

# =============================================================== panel b: MODEL
BY = 2.80                                             # top edge of panels b and c
PB = dict(x=0.2, y=BY, w=3.65, h=2.32)
panel(PB['x'], PB['y'], PB['w'], PB['h'], 'b', 'Model: dual-RSSM world model',
      'Two RSSMs learn how the boat moves and what it sees', BLUE)
rrect(0.56, BY + 0.47, 0.36, 0.18, r=0.06, fc=INK, ec='none', z=20)
text(0.74, BY + 0.564, '$o_t$', size=6.4, color='white', weight='bold', ha='center', z=21)
L1, L2 = BY + 0.99, BY + 1.75                        # centre lines of the two RSSM lanes
LANES = [(L1, BLUE, DARK['blue'], 'Dynamics RSSM', icon_vel, 'reconstruct $\\hat{v}$', 'frozen', 'snow'),
         (L2, GREEN, DARK['green'], 'Environment RSSM', icon_fan, 'reconstruct scan', 'fine-tuned', 'gear')]
for ly, col, dark, name, ic, dec, blab, kind in LANES:
    ic(0.78, ly, 0.085, col)
    arrow((0.98, ly), (1.18, ly), color=col, lw=1.2, ms=8)
    model_box(1.2, ly - 0.26, col, name, blab, kind, dark)
    arrow((2.35, ly), (2.47, ly), color=col, lw=1.2, ms=8)
    sphere(2.68, ly, 0.16, col, dark)
    route([(2.68, ly + 0.21), (2.68, ly + 0.34), (0.78, ly + 0.34), (0.78, ly + 0.15)],
          color=col, lw=0.6, dashed=True, r=0.05, ms=6, z=12)
    text(1.7, ly + 0.455, dec, size=5.8, color=col, weight='bold', ha='center', z=22)
# o_t fans out to both lanes
arrow((0.56, BY + 0.56), (0.42, BY + 0.56), color=GREEN, lw=1.1, ms=1, z=14)
route([(0.42, BY + 0.56), (0.42, L2), (0.63, L2)], color=GREEN, lw=1.1, ms=8, r=0.08)
arrow((0.755, BY + 0.65), (0.78, L1 - 0.13), color=BLUE, lw=1.1, ms=8)
# action feeds the dynamics
pill(1.25, BY + 0.455, 0.3, 0.18, '$a_t$', CORAL, size=6.4)
arrow((1.4, BY + 0.635), (1.4, L1 - 0.26), color=CORAL, lw=1.0, ms=7, z=16)
text(1.62, BY + 0.545, 'thruster action', size=5.8, color=INK, z=22)
# joint latent
tile = rrect(2.98, L1 + 0.11, 0.8, 0.54, r=0.09, fc='white', ec='none', lw=0, z=18)
grad(tile, mix(BLUE, 0.15), mix(GREEN, 0.15), horizontal=True, z=18.1)
for i in range(10):
    for j in range(5):
        ax.add_patch(Circle(PT(3.05 + i * 0.074, L1 + 0.20 + j * 0.1), 0.0115, fc='white', ec='none', alpha=0.8, zorder=19))
arrow((2.825, L1 + 0.135), (2.97, L1 + 0.275), color=BLUE, lw=1.3, ms=8)
arrow((2.825, L2 - 0.135), (2.97, L2 - 0.275), color=GREEN, lw=1.3, ms=8)
text(3.38, L1 - 0.02, '$z_t$  \u00b7  60-d', size=7.0, weight='bold', ha='center', z=22)
text(3.38, L2, 'joint latent', size=5.8, color=INK, ha='center', z=22)
text(3.38, L2 + 0.13, 'solid = posterior', size=5.8, color=INK, ha='center', z=22)
text(3.38, L2 + 0.26, 'dashed = prior', size=5.8, color=INK, ha='center', z=22)

# ================================================================= panel c: ACT
AY = BY + 0.98                                       # centre line of the actor card
PC = dict(x=4.25, y=BY, w=2.1, h=2.32)
panel(PC['x'], PC['y'], PC['w'], PC['h'], 'c', 'Act: policy in the loop',
      'From latent state to thrust', CORAL)
card = rrect(4.45, AY - 0.33, 1.27, 0.66, r=0.1, fc='white', ec='none', lw=0, z=18)
grad(card, mix(CORAL, 0.05), '#D63B7A', horizontal=True, z=18.1)
icon_mlp(4.49, AY - 0.33, 'white')
text(4.90, AY - 0.12, 'Actor $\\pi(a\\,|\\,z)$', size=6.8, color='white', weight='bold', z=22)
text(4.90, AY + 0.10, '60 \u2192 200 \u2192 200 \u2192 2', size=5.8, color='white', z=22)
arrow((3.85, AY), (4.45, AY), color=INK, lw=1.4, ms=9)
text(4.16, AY - 0.155, '$z_t$', size=6.6, weight='bold', ha='center', z=22)
arrow((5.72, AY), (5.85, AY), color=CORAL, lw=1.2, ms=8)
rrect(5.85, AY - 0.33, 0.3, 0.6, r=0.08, fc=mix(CORAL, 0.92), ec=CORAL, lw=0.6, z=18)
icon_prop(6.0, AY - 0.18, 0.1, CORAL)
icon_prop(6.0, AY + 0.12, 0.1, CORAL)
text(6.0, AY + 0.39, 'L / R thrust', size=5.8, color=DARK['coral'], weight='bold', ha='center', z=22)
# deployment wrapper
WY = AY + 0.57
rrect(4.47, WY, 1.68, 0.67, r=0.09, fc=mix(AMBER, 0.84), ec='#D9A400', lw=0.7, z=18)
text(4.56, WY + 0.11, 'Deployment wrapper', size=6.0, color=DARK['amber'], weight='bold', z=21)
pill(4.55, WY + 0.245, 0.72, 0.18, 'CIRCLE \u00b7 actor', 'white', tc=DARK['coral'], size=5.8, ec=CORAL)
pill(5.49, WY + 0.245, 0.58, 0.18, 'RE-ANCHOR', 'white', tc=DARK['amber'], size=5.8, ec='#D9A400')
text(5.38, WY + 0.335, '\u2194', size=8, color=DARK['amber'], ha='center', z=22)
text(4.56, WY + 0.55, 're-anchors the boat in \u2248 8% of steps', size=5.8, color=INK, z=22)
arrow((5.0, WY), (5.0, AY + 0.33), color='#D9A400', lw=0.8, dashed=True, ms=6, z=14)

# =============================================================== panel d: DREAM
DY = BY + 2.32 + 0.46                                # top edge of panel d
PD = dict(x=0.2, y=DY, w=6.15, h=2.04)
panel(PD['x'], PD['y'], PD['w'], PD['h'], 'd', 'Dream: the policy is trained in imagination',
      'World model rolls 15 imagined steps ahead from replayed states \u00b7 no simulator runs needed', VIOLET, bg='#FAF8FF')
# thought bubbles from the world model (b) down to the dream (d)
for (bx_, by_, r_) in ((3.2, BY + 2.42, 0.025), (3.05, BY + 2.53, 0.04), (2.85, BY + 2.65, 0.06)):
    ax.add_patch(Circle(PT(bx_, by_), r_, fc='#E9E4FF', ec=VIOLET, lw=0.5, zorder=14))
route([(1.0, BY + 2.32), (1.0, DY)], color=VIOLET, lw=1.2, dashed=True, ms=9, z=14)
text(1.08, BY + 2.55, 'start states', size=6.0, color=DARK['violet'], weight='bold', z=22)
TY = DY + 1.11                                       # centre line of the imagined steps
icon_db(0.72, TY, 0.2, '#7C8DA6')
text(0.72, TY + 0.32, 'replay buffer', size=6.0, weight='bold', ha='center', z=22)
text(0.72, TY + 0.44, 'real episodes', size=5.8, color=INK, ha='center', z=22)
TH = [1.5, 2.3, 3.1, 3.9, 4.7]
PHI = [205, 255, 305, 355, 45]
for k, (tx, ph) in enumerate(zip(TH, PHI)):
    th = rrect(tx, TY - 0.3, 0.6, 0.6, r=0.09, fc='#F1EDFF', ec='#CFC5F5', lw=0.6, z=17)
    clipped(th, lambda tx=tx, ph=ph: (blob(tx + 0.3, TY, 0.13, 11, ring=mix(GREEN, 0.2), z=18, alpha=0.7),
                                       ax.add_patch(Ellipse(PT(tx + 0.3, TY), 0.48, 0.40, fc='none', ec=VIOLET, lw=0.5, ls=(0, (1.2, 1.4)), zorder=18.5)),
                                       boat(tx + 0.3 + 0.24 * np.cos(np.deg2rad(ph)), TY - 0.20 * np.sin(np.deg2rad(ph)),
                                            np.deg2rad(180 - ph), L=0.15, z=19, ghost=True)))
    if k < 4:
        arrow((tx + 0.6, TY), (tx + 0.8, TY), color=VIOLET, lw=0.8, dashed=True, ms=6, z=19)
        text(tx + 0.7, TY - 0.17, '\u03c0', size=6.2, color=DARK['coral'], weight='bold', style='italic', ha='center', z=22)
        text(tx + 0.7, TY + 0.17, 'p', size=6.2, color=DARK['green'], weight='bold', style='italic', ha='center', z=22)
    hgt = [0.05, 0.08, 0.12, 0.09, 0.05][k]     # imagined reward above each step
    ax.add_patch(Rectangle(PT(tx + 0.23, TY - 0.33 - hgt), 0.14, hgt, fc=PURPLE, ec='none', zorder=19))
arrow((0.98, TY), (1.48, TY), color=VIOLET, lw=0.8, dashed=True, ms=6, z=19)
text(1.63, TY - 0.37, '$\\hat{r}$', size=6.4, color=DARK['purple'], weight='bold', ha='center', z=22)   # the purple bars
route([(1.5, TY - 0.40), (1.5, TY - 0.51), (5.3, TY - 0.51), (5.3, TY - 0.40)], color=MUTED, lw=0.5, head=False, r=0.04, z=12)
chip(1.5, TY + 0.47, 1.42, 0.38, ORANGE, DARK['orange'], 'Critic $V(z)$', 'two-hot \u00b7 EMA target')
arrow((2.92, TY + 0.66), (3.14, TY + 0.66), color=INK, lw=1.0, ms=7)
text(3.03, TY + 0.51, '\u03bb', size=6.2, weight='bold', ha='center', z=22)
chip(3.15, TY + 0.47, 1.42, 0.38, CORAL, DARK['coral'], 'Update actor', '+ critic \u00b7 2,000 it.',
     icon=lambda x, y: icon_bolt(x, y, 0.09, CORAL))
chip(4.85, TY + 0.47, 1.3, 0.38, BLUE, DARK['blue'], 'BC anchor', 'expert demos',
     icon=lambda x, y: icon_anchor(x, y, 0.09, BLUE))
chip(5.58, TY - 0.3, 0.57, 0.6, PURPLE, DARK['purple'], 'Reward', 'ensemble \u00d75')
arrow((5.6, TY - 0.35), (5.38, TY - 0.45), color=PURPLE, lw=0.8, ms=6, z=19)
arrow((3.4, TY + 0.32), (3.4, TY + 0.45), color=VIOLET, lw=1.0, ms=7, z=19)
arrow((4.85, TY + 0.66), (4.60, TY + 0.66), color=BLUE, lw=0.9, dashed=True, ms=6, z=19)
route([(4.45, TY + 0.47), (4.45, TY + 0.38), (5.46, TY + 0.38), (5.46, BY + 2.32)], color=VIOLET, lw=1.2, dashed=True, ms=9, r=0.1, z=14)
text(5.38, TY - 0.77, 'update', size=6.0, color=DARK['violet'], weight='bold', ha='right', z=22)

# ============================================================ closed loop (real time)
route([(5.05, 2.335), (5.05, 2.57), (0.588, 2.57), (0.588, BY + 0.47)], color=INK, lw=1.4, ms=9, z=15)
text(3.9, 2.46, '$o_t$  \u00b7  547-d  \u00b7  12 Hz', size=6.4, weight='bold', ha='center', z=22)
route([(6.15, AY), (6.53, AY), (6.53, oy + oh / 2), (6.35, oy + oh / 2)], color=CORAL, lw=1.4, ms=9, z=15)
text(5.15, 2.70, '$a_t$ \u2192 thrusters', size=6.2, color=DARK['coral'], weight='bold', z=22)

if __name__ == '__main__':
    out = sys.argv[1]
    dpi = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DPI
    fig.savefig(out, dpi=dpi, facecolor='white')
    if len(sys.argv) > 3:
        fig.savefig(sys.argv[3], facecolor='white')
    if len(sys.argv) > 4:
        fig.savefig(sys.argv[4], facecolor='white')
    print('saved', out)
