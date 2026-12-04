#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""illus.py - small top-down scenes and pictograms for the SI schematics
(Figure S2 and S3), drawn on a panelstyle canvas in top-down inches.

Scenes are schematic: they explain the geometry and the logic, they do not
show measured data."""
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon, Rectangle, Wedge  # noqa: F401

import panelstyle as ps

WATER = '#F3FAFD'
RED = '#E53935'
NAVY = '#1F3A5F'


# ------------------------------------------------------------------ scenes
def scene(x, y, w, h, title=None, z=2):
    """rounded water-coloured scene; optional title inside the top-left corner"""
    p = ps.rrect(x, y, w, h, r=0.07, fc=WATER, ec=ps.LINE, lw=0.6, z=z)
    if title:
        ps.text(x + 0.10, y + 0.13, title, size=6.0, weight='bold', z=31)
    return p


def _td(a):
    """data coordinates (y up) -> top-down inches"""
    return np.column_stack([a[:, 0], ps.H - a[:, 1]])


def bloom(cx, cy, r, seed=3, th=0.62, target=None, z=4, amp=1.0):
    """green bloom patch with its red threshold contour (at the fraction th of
    the patch radius) and an optional dashed target line; returns both outlines
    as top-down points"""
    v = ps.blob(cx, cy, r, seed, z=z, amp=amp)
    c = np.array([cx, ps.H - cy])
    th_v = c + th * (v - c)
    ps.ax.add_patch(Polygon(th_v, closed=True, fc='none', ec=RED, lw=0.9, zorder=z + 0.4))
    tg_v = None
    if target:
        tg_v = c + target * (v - c)
        ps.ax.add_patch(Polygon(tg_v, closed=True, fc='none', ec=NAVY, lw=0.8, ls=(0, (2.4, 1.6)), zorder=z + 0.5))
    return _td(th_v), (None if tg_v is None else _td(tg_v))


def line(pts, color, lw=0.9, ls='-', z=12, alpha=1.0):
    """polyline through top-down points"""
    p = np.asarray(pts, dtype=float)
    ps.ax.plot(p[:, 0], ps.H - p[:, 1], color=color, lw=lw, ls=ls, zorder=z, alpha=alpha, solid_capstyle='round')


def ring(cx, cy, r, n=120, wob=0.0, phase=0.0):
    """closed curve around (cx, cy); wob > 0 makes it irregular"""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + wob * np.sin(3 * th + phase) + 0.5 * wob * np.sin(7 * th + 1.3))
    return np.column_stack([cx + rr * np.cos(th), cy + rr * np.sin(th)])


def hull(pts):
    """convex hull of top-down points (monotone chain)"""
    P = sorted(map(tuple, np.asarray(pts, dtype=float)))

    def half(points):
        out = []
        for p in points:
            while len(out) >= 2:
                a, b = np.subtract(out[-1], out[-2]), np.subtract(p, out[-1])
                if a[0] * b[1] - a[1] * b[0] <= 0:
                    out.pop()
                else:
                    break
            out.append(p)
        return out
    lower, upper = half(P), half(P[::-1])
    return np.array(lower[:-1] + upper[:-1])


def dent_ring(cx, cy, a=0.27, b=0.235, ang=3.9, depth=0.085, width=0.5, n=200):
    """closed egg-shaped lap with one inward dent, so that its convex hull is visible"""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = a * b / np.hypot(b * np.cos(th), a * np.sin(th))
    r = r - depth * np.exp(-(np.angle(np.exp(1j * (th - ang))) / width) ** 2)
    return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])


def head_at(pts, color, size=0.045, z=14, at_end=True):
    """arrow head on the end (or the start) of a top-down polyline"""
    p = np.asarray(pts, dtype=float)
    a, b = (p[-2], p[-1]) if at_end else (p[1], p[0])
    ang = np.arctan2(b[1] - a[1], b[0] - a[0])
    ps.head_tri(b[0], b[1], ang, size=size, color=color, z=z)


def dim(p0, p1, color, lw=0.7, z=25, ms=4):
    """double-headed dimension arrow between two top-down points"""
    ps.ax.add_patch(FancyArrowPatch(ps.PT(*p0), ps.PT(*p1), arrowstyle='<|-|>', mutation_scale=ms, lw=lw, color=color,
                                    zorder=z, shrinkA=0, shrinkB=0))


def callout(p_from, p_target, p_text, text, color=ps.INK, size=5.2, ha='left', weight='normal', leader=ps.MUTED):
    """label with a thin leader line from p_from to p_target"""
    ps.arrow(p_from, p_target, color=leader, lw=0.5, ms=3, z=24)
    ps.text(p_text[0], p_text[1], text, size=size, color=color, ha=ha, va='center', weight=weight, z=30)


# ------------------------------------------------------------------ pictograms
def icon_laptop(cx, cy, s, color, z=30):
    x0, y0 = ps.PT(cx, cy)
    ps.ax.add_patch(Rectangle((x0 - 0.62 * s, y0 + 0.02 * s), 1.24 * s, 0.86 * s, fc=ps.mix(color, 0.86), ec=color,
                              lw=0.7, zorder=z))
    ps.ax.add_patch(Rectangle((x0 - 0.50 * s, y0 + 0.13 * s), 1.0 * s, 0.62 * s, fc=color, ec='none', alpha=0.3,
                              zorder=z + 0.1))
    ps.ax.add_patch(Polygon([(x0 - 0.92 * s, y0 + 0.02 * s), (x0 + 0.92 * s, y0 + 0.02 * s),
                             (x0 + 0.74 * s, y0 - 0.26 * s), (x0 - 0.74 * s, y0 - 0.26 * s)], closed=True,
                            fc=ps.mix(color, 0.55), ec=color, lw=0.7, zorder=z + 0.2))


def icon_server(cx, cy, s, color, z=30):
    x0, y0 = ps.PT(cx, cy)
    for dy in (0.62, 0.0, -0.62):
        y = y0 + dy * s
        ps.ax.add_patch(Rectangle((x0 - 0.75 * s, y - 0.25 * s), 1.5 * s, 0.5 * s, fc=ps.mix(color, 0.86), ec=color,
                                  lw=0.7, zorder=z))
        ps.ax.add_patch(Circle((x0 + 0.52 * s, y), 0.07 * s, fc=color, ec='none', zorder=z + 0.1))
        for k in range(3):
            x = x0 - 0.56 * s + k * 0.15 * s
            ps.ax.plot([x, x], [y - 0.09 * s, y + 0.09 * s], color=color, lw=0.6, zorder=z + 0.1)


def icon_net(cx, cy, s, color, layers=(2, 3, 2), z=30):
    """small feed-forward network"""
    x0, y0 = ps.PT(cx, cy)
    w, h = 1.5 * s, 1.0 * s
    cols = []
    for k, n in enumerate(layers):
        x = x0 - w / 2 + k * w / (len(layers) - 1)
        ys = np.linspace(y0 + h / 2, y0 - h / 2, n) if n > 1 else [y0]
        cols.append([(x, y) for y in ys])
    for a, b in zip(cols[:-1], cols[1:]):
        for p in a:
            for q in b:
                ps.ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.3, alpha=0.55, zorder=z)
    for col in cols:
        for p in col:
            ps.ax.add_patch(Circle(p, 0.075 * s, fc=color, ec='white', lw=0.4, zorder=z + 0.1))


def icon_search(cx, cy, s, color, z=30):
    """magnifier over a slider: one variable is examined"""
    x0, y0 = ps.PT(cx, cy)
    ps.ax.add_patch(Circle((x0 - 0.12 * s, y0 + 0.12 * s), 0.46 * s, fc='white', ec=color, lw=1.0, zorder=z))
    ps.ax.plot([x0 + 0.21 * s, x0 + 0.62 * s], [y0 - 0.21 * s, y0 - 0.62 * s], color=color, lw=1.4, zorder=z,
               solid_capstyle='round')
    ps.ax.plot([x0 - 0.40 * s, x0 + 0.16 * s], [y0 + 0.12 * s] * 2, color=ps.MUTED, lw=0.7, zorder=z + 0.1)
    ps.ax.add_patch(Circle((x0 + 0.02 * s, y0 + 0.12 * s), 0.07 * s, fc=color, ec='none', zorder=z + 0.2))


def icon_trophy(cx, cy, s, color, z=30):
    x0, y0 = ps.PT(cx, cy)
    for sgn, t0 in ((-1, 90), (1, -90)):
        ps.ax.add_patch(Arc((x0 + sgn * 0.60 * s, y0 + 0.34 * s), 0.44 * s, 0.48 * s, theta1=t0, theta2=t0 + 180,
                            color=color, lw=0.7, zorder=z))
    ps.ax.add_patch(Wedge((x0, y0 + 0.38 * s), 0.50 * s, 180, 360, fc=ps.mix(color, 0.5), ec=color, lw=0.7, zorder=z + 0.1))
    ps.ax.add_patch(Rectangle((x0 - 0.50 * s, y0 + 0.38 * s), 1.0 * s, 0.09 * s, fc=ps.mix(color, 0.5), ec=color,
                              lw=0.7, zorder=z + 0.1))
    ps.ax.plot([x0, x0], [y0 - 0.12 * s, y0 - 0.42 * s], color=color, lw=1.2, zorder=z + 0.1)
    ps.ax.add_patch(Rectangle((x0 - 0.32 * s, y0 - 0.60 * s), 0.64 * s, 0.17 * s, fc=color, ec='none', zorder=z + 0.1))


def icon_bars(cx, cy, s, color, z=30):
    x0, y0 = ps.PT(cx, cy)
    for k, h in enumerate((0.45, 0.95, 0.62)):
        x = x0 - 0.72 * s + k * 0.50 * s
        ps.ax.add_patch(Rectangle((x, y0 - 0.5 * s), 0.32 * s, h * s, fc=color if k != 1 else ps.mix(color, 0.45),
                                  ec='none', zorder=z))
    ps.ax.plot([x0 - 0.85 * s, x0 + 0.85 * s], [y0 - 0.5 * s] * 2, color=ps.INK, lw=0.8, zorder=z + 0.1)


def gauge(cx, cy, r, frac, color, z=20, tick_label='50'):
    """semicircular gauge from 0 (left) to 100 (right) with a red tick at the middle"""
    x0, y0 = ps.PT(cx, cy)
    ps.ax.add_patch(Wedge((x0, y0), r, 0, 180, width=0.22 * r, fc=ps.mix(color, 0.78), ec='none', zorder=z))
    ps.ax.add_patch(Wedge((x0, y0), r, 180 * (1 - frac), 180, width=0.22 * r, fc=color, ec='none', zorder=z + 0.1))
    a = np.deg2rad(180 * (1 - frac))
    ps.ax.plot([x0, x0 + 0.70 * r * np.cos(a)], [y0, y0 + 0.70 * r * np.sin(a)], color=ps.INK, lw=1.0,
               zorder=z + 0.2, solid_capstyle='round')
    ps.ax.add_patch(Circle((x0, y0), 0.08 * r, fc=ps.INK, ec='none', zorder=z + 0.3))
    ps.ax.plot([x0, x0], [y0 + 0.76 * r, y0 + 1.10 * r], color=RED, lw=1.0, zorder=z + 0.3)
    ps.text(cx, cy - 0.78 * r - 0.10, tick_label + '%', size=5.0, color=RED, ha='center', weight='bold', z=z + 0.3)


def loop_arrows(cx, cy, r, color, lw=1.1, z=20, span=140, start=(25, 205)):
    """two arc arrows forming a cycle; start = the two angles (deg, y up) where the arcs begin,
    so the gaps between the arcs can be turned away from incoming arrows"""
    x0, y0 = ps.PT(cx, cy)
    for a0 in start:
        ps.ax.add_patch(Arc((x0, y0), 2 * r, 2 * r, theta1=a0, theta2=a0 + span, color=color, lw=lw, zorder=z))
        a1 = np.deg2rad(a0 + span)
        ps.head_tri(cx + r * np.cos(a1), cy - r * np.sin(a1), a1 + np.pi / 2, size=0.05, color=color, z=z + 0.1)


def icon_cell(cx, cy, s, color, z=30):
    """recurrent cell: a state dot feeds the next one, a loop feeds it back"""
    x0, y0 = ps.PT(cx, cy)
    ps.ax.add_patch(Circle((x0 - 0.40 * s, y0), 0.17 * s, fc='white', ec=color, lw=0.8, zorder=z))
    ps.ax.add_patch(Circle((x0 + 0.40 * s, y0), 0.17 * s, fc=color, ec=color, lw=0.8, zorder=z))
    ps.ax.add_patch(FancyArrowPatch((x0 - 0.20 * s, y0), (x0 + 0.20 * s, y0), arrowstyle='-|>', mutation_scale=4,
                                    lw=0.7, color=color, zorder=z))
    ps.ax.add_patch(FancyArrowPatch((x0 + 0.40 * s, y0 + 0.17 * s), (x0 - 0.40 * s, y0 + 0.17 * s), arrowstyle='-|>',
                                    mutation_scale=4, lw=0.6, color=color, connectionstyle='arc3,rad=-0.6', zorder=z))


def icon_latent(cx, cy, s, color, z=30):
    """chain of latent states"""
    for k in range(3):
        x = cx + (k - 1) * 0.60 * s
        ps.ax.add_patch(Circle(ps.PT(x, cy), 0.14 * s, fc=color if k else 'white', ec=color, lw=0.8, zorder=z))
        if k:
            ps.arrow((x - 0.60 * s + 0.16 * s, cy), (x - 0.16 * s, cy), color, lw=0.7, ms=4, z=z)


def stack(x, y, w, h, title, sub=None, color=ps.GREEN, icon=None, dark=None, size=5.8, sub_size=5.2):
    """light rounded tile with an icon on the left, a bold title and a muted line"""
    ps.rrect(x, y, w, h, r=0.07, fc=ps.mix(color, 0.93), ec=color, lw=0.7, z=18)
    tx = x + 0.10
    if icon:
        icon(x + 0.19, y + h / 2, 0.09, color)
        tx = x + 0.36
    ps.text(tx, y + h / 2 + (0.06 if sub else 0.0), title, size=size, color=dark or ps.INK, weight='bold', z=22)
    if sub:
        ps.text(tx, y + h / 2 + 0.135, sub, size=sub_size, color=ps.MUTED, z=22)


def phase_number(cx, cy, n, color, dark, r=0.12):
    ps.ax.add_patch(Circle(ps.PT(cx, cy), r, fc='white', ec=color, lw=1.2, zorder=20))
    ps.text(cx, cy + 0.003, str(n), size=7.0, color=dark, weight='bold', ha='center', z=22)
