#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_si_map_figs_v2.py - SI Figures S1, S4, S8 and S9 (version 2), drawn from
archived closed-loop missions.

    python make_si_map_figs_v2.py [s1 s4 s8 s9]

Version 2 is the drawing of make_si_new_figs.py with aligned panel headers:
one font size per header (6.5 pt in the three-column grids, 7.0 pt in the two
wide panels of S1), the bold letter and the bold title on one baseline, the
subtitle starting under the title, 5 pt of clear space between the subtitle
and the top of the map, and the whole header flush with the left edge of the
map.  The gap between map rows is widened to make room.  No text is grey and
every font is Arial, mathtext included.

Reads the archived mission files (read-only) from bloom_env_out/results_final
and from the copy of the WSL archive given by BLOOM_EXTRA_DATA.  Writes
docs/figures/<name>_v2.png (600 dpi) plus docs/figures/vector/<name>_v2.pdf
and .svg; no existing file is overwritten.  Panel letters are lower-case."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import Rectangle, Polygon  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from scipy.ndimage import label as cc_label  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

ARIAL = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'svg.fonttype': 'none',
         'pdf.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
         'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold'}
HEAD = dict(size=6.5)                                   # three-column grids (S4, S8, S9)
HEAD_WIDE = dict(size=7.0, indent=10.0)                 # the two wide panels of S1
HEAD_RULE = dict(size=6.5, indent=2.84,                 # S4 rule cell: title only, starting at the
                 gap=5.0 + 6.5 * 1.35)                  # box edge, on the neighbours' title baseline


def setup():
    """figstyle defaults with every font pinned to Arial, mathtext included"""
    fs.setup()
    plt.rcParams.update(ARIAL)

EXTRA = Path(os.environ.get('BLOOM_EXTRA_DATA', 'D:/usv_staging/_v8_work/data'))   # copy of the WSL archive
DARK, LIGHT, ZONE = "#146b36", "#86cd7b", "#7a8696"

# ------------------------------------------------------------------ data glue
_orig_load = fs.load_episode


def load_episode(npz, i):
    for d in (fs.DATA, EXTRA):
        if (d / npz).exists():
            z = np.load(d / npz, allow_pickle=False)
            return z[f"ep{i}"], z[f"f{i}"], z["fx"], z["fy"]
    raise FileNotFoundError(npz)


fs.load_episode = load_episode


def n_episodes(npz):
    for d in (fs.DATA, EXTRA):
        if (d / npz).exists():
            z = np.load(d / npz, allow_pickle=False)
            return len([k for k in z.files if k.startswith("ep") and k[2:].isdigit()])
    raise FileNotFoundError(npz)


def laps(ep):
    """Lap count with the project's own definition (analyze_stat.py)."""
    x, y = ep[:, 0], ep[:, 1]
    ang = np.unwrap(np.arctan2(y - y.mean(), x - x.mean()))
    return abs(np.diff(ang).sum() / (2 * np.pi))


def score(ep, F, fx, fy):
    """(containment fraction, B90 cells inside the hull, B90 cells outside)."""
    frac = fs.containment(ep, F, fx, fy)
    x, y = ep[:, 0], ep[:, 1]
    X, Y = np.meshgrid(fx, fy)
    pts = np.stack([x, y], 1)
    poly = MplPath(pts[ConvexHull(pts).vertices])
    near = (np.hypot(X - x.mean(), Y - y.mean()) < 90.0) & (F >= 0.5) & ~np.isnan(F)
    inside = poly.contains_points(np.stack([X[near], Y[near]], 1))
    return frac, int(inside.sum()), int((~inside).sum())


def compact(ep, F, fx, fy):
    """Short one-line metrics used as the subtitle of a map panel."""
    frac = fs.containment(ep, F, fx, fy)
    txt = "0% (no contact)" if frac != frac else "%d%% contained" % round(frac * 100)
    return "%s · %.1f laps · %.0f m" % (txt, laps(ep), fs.path_length(ep)), frac


def typical(npz):
    """Index of the mission whose containment is closest to the file median
    (no-contact missions count as 0): a representative, not a best, case."""
    vals = []
    for i in range(n_episodes(npz)):
        try:
            ep, F, fx, fy = load_episode(npz, i)
            f = fs.containment(ep, F, fx, fy)
            vals.append(0.0 if f != f else f)
        except Exception:
            vals.append(0.0)
    med = float(np.median(vals))
    return int(np.argmin([abs(v - med) for v in vals])), vals


def pick(npz, target, margin=12.0):
    """Mission whose containment is closest to `target` and whose track stays
    inside the mapped zone (so that no part of the panel lacks field data)."""
    best = None
    for i in range(n_episodes(npz)):
        ep, F, fx, fy = load_episode(npz, i)
        if len(ep) < 100:
            continue
        f = fs.containment(ep, F, fx, fy)
        if f != f:
            continue
        x, y = ep[:, 0], ep[:, 1]
        if x.min() < fx[0] + margin or x.max() > fx[-1] - margin or y.min() < fy[0] + margin or y.max() > fy[-1] - margin:
            continue
        if best is None or abs(f - target) < best[0]:
            best = (abs(f - target), i, f)
    return best[1], best[2]


def geometry(ep, F, fx, fy):
    x, y = ep[:, 0], ep[:, 1]
    X, Y = np.meshgrid(fx, fy)
    r = float(np.hypot(x - x.mean(), y - y.mean()).max())
    bl = (F >= 0.5) & ~np.isnan(F)
    d = float(np.hypot(X[bl] - x.mean(), Y[bl] - y.mean()).min()) if bl.any() else 0.0
    return r, d


def auto_side(ep, F, fx, fy):
    """Window that shows the whole orbit and the nearest bloom."""
    r, d = geometry(ep, F, fx, fy)
    return max(2.9 * r, 2.4 * d + 60.0, 90.0)


def window(ep, side, fx, fy, m=12.0):
    """Square window around the hull; pulled over the mapped zone when the
    hull can stay inside it.  Never clips the trajectory."""
    pts = np.stack([ep[:, 0], ep[:, 1]], 1)
    v = ConvexHull(pts).vertices
    x0, x1, y0, y1 = pts[v, 0].min(), pts[v, 0].max(), pts[v, 1].min(), pts[v, 1].max()
    s = max(side, (x1 - x0) + 40.0, (y1 - y0) + 40.0)
    half = s / 2
    out = []
    for lo, hi, dlo, dhi in ((x0, x1, fx[0], fx[-1]), (y0, y1, fy[0], fy[-1])):
        c = (lo + hi) / 2
        hull_rng = (hi + m - half, lo - m + half)          # keeps the hull inside
        zone_rng = (dlo + half, dhi - half)                # keeps the window in the mapped zone
        if zone_rng[0] <= zone_rng[1]:
            a, b = max(hull_rng[0], zone_rng[0]), min(hull_rng[1], zone_rng[1])
            if a <= b:
                c = min(max(c, a), b)
            else:
                c = min(max(c, hull_rng[0]), hull_rng[1])
        out.append(c)
    return out[0], out[1], s


# ------------------------------------------------------------------ drawing bits
def scale_bar(ax, length, label):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xa = x0 + 0.065 * (x1 - x0)
    ya = y0 + 0.075 * (y1 - y0)
    ax.plot([xa, xa + length], [ya, ya], color=fs.INK, lw=1.8, solid_capstyle="butt",
            zorder=13, path_effects=[pe.withStroke(linewidth=2.8, foreground="white")])
    ax.text(xa + length / 2, ya + 0.02 * (y1 - y0), label, ha="center", va="bottom",
            fontsize=5.5, color=fs.INK, zorder=13,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])


def bar_for(ax, s):
    if s <= 150:
        scale_bar(ax, 20, "20 m")
    elif s <= 360:
        scale_bar(ax, 100, "100 m")
    elif s <= 700:
        scale_bar(ax, 200, "200 m")
    else:
        scale_bar(ax, 500, "500 m")


def map_zone(ax, fx, fy):
    """Outline of the mapped patch zone where the window leaves the snapshot."""
    ax.add_patch(Rectangle((fx[0], fy[0]), fx[-1] - fx[0], fy[-1] - fy[0], fill=False,
                           ec=ZONE, lw=0.45, ls=(0, (2.2, 1.4)), zorder=1.5))


def full_map(ax, npz, i, side=None):
    """One archived mission drawn with the paper's common map style."""
    ep, F, fx, fy = load_episode(npz, i)
    x, y = ep[:, 0], ep[:, 1]
    if side is None:
        side = auto_side(ep, F, fx, fy)
    cx, cy, s = window(ep, side, fx, fy)
    ax.set_xlim(cx - s / 2, cx + s / 2)
    ax.set_ylim(cy - s / 2, cy + s / 2)
    ax.set_aspect("equal", adjustable="box")
    fs.draw_field(ax, F, fx, fy)
    if s > (fx[-1] - fx[0]) or cx - s / 2 < fx[0] or cx + s / 2 > fx[-1] or cy - s / 2 < fy[0] or cy + s / 2 > fy[-1]:
        map_zone(ax, fx, fy)
    fs.draw_scoring_circle(ax, ep)
    fs.draw_trajectory(ax, x, y)
    fs.draw_hull(ax, x, y)
    fs.draw_spawn(ax, x[0], y[0])
    fs.style_map_axes(ax, step=20.0 if s <= 120 else 50.0 if s <= 200 else 100.0 if s <= 520 else 200.0)
    bar_for(ax, s)
    return ep, F, fx, fy, s


def cell_layer(ax, F, fx, fy, colors):
    """Grid cells painted with per-category RGBA colours (land kept tan)."""
    dx, dy = fx[1] - fx[0], fy[1] - fy[0]
    extent = (fx[0] - dx / 2, fx[-1] + dx / 2, fy[0] - dy / 2, fy[-1] + dy / 2)
    rgba = np.zeros(F.shape + (4,))
    rgba[np.isnan(F)] = list(to_rgb(fs.LAND)) + [1.0]
    rgba[~np.isnan(F)] = [1.0, 1.0, 1.0, 1.0]
    for mask, col in colors:
        rgba[mask] = list(to_rgb(col)) + [1.0]
    ax.imshow(rgba, origin="lower", extent=extent, interpolation="nearest", zorder=0)
    return extent


# --------------------------------------------------------------------- Figure S1
def fig_s1():
    """Idealized vs realistic bloom field, whole evaluation window."""
    setup()
    W, left, top, gx = 6.75, 0.47, 0.46, 0.16
    pw = (W - left - 0.06 - gx) / 2
    ph = pw * 340.0 / 600.0
    H = top + ph + 0.70
    fig = plt.figure(figsize=(W, H))
    axes = fs.grid_axes(fig, 1, 2, left=left, top=top, w=pw, h=ph, gx=gx, gy=0)
    panels = [("stat_hier_v4.npz", "a", "Idealized training field",
               "Hard zeros outside the patches"),
              ("real20_realS.npz", "b", "Realistic field",
               "Background 0.12 + smooth and speckle variation")]
    for ax, (npz, letter, title, sub) in zip(axes.flat, panels):
        best = None
        for i in range(n_episodes(npz)):
            ep, F, fx, fy = load_episode(npz, i)
            M = (F >= 0.5) & ~np.isnan(F)
            k = cc_label(M)[1]
            if not 3 <= k <= 5:
                continue
            ys, xs = np.nonzero(M)
            off = max(abs(fx[xs]).max(), abs(fy[ys]).max())
            if best is None or off < best[0]:
                best = (off, i)
        i = best[1]
        ep, F, fx, fy = load_episode(npz, i)
        dx, dy = fx[1] - fx[0], fy[1] - fy[0]
        ax.set_xlim(fx[0] - dx / 2, fx[-1] + dx / 2)
        ax.set_ylim(fy[0] - dy / 2, fy[-1] + dy / 2)
        ax.set_aspect("equal", adjustable="box")
        fs.draw_field(ax, F, fx, fy)
        ax.set_xticks([-200, -100, 0, 100, 200])
        ax.set_yticks([-100, 0, 100])
        ax.tick_params(labelsize=6, length=2.4, width=0.6, pad=1.5, direction="out")
        for sp in ax.spines.values():
            sp.set_color("#8a94a3")
        ax.set_xlabel("x (m)", labelpad=1.5)
        ax.set_ylabel("y (m)", labelpad=1.5)
        fin = F[~np.isnan(F)]
        print("  (%s) %s ep%d: %d patches, background median %.3f, bloom cells %.1f%%"
              % (letter, npz, i, cc_label((F >= 0.5) & ~np.isnan(F))[1],
                 np.median(fin), 100 * (fin >= 0.5).mean()))
        fs.panel_header(ax, letter, title, sub, **HEAD_WIDE)
    scale_bar(axes[0, 0], 100, "100 m")
    cb = fs.concentration_legend(fig, (left + 0.05, top + ph + 0.36, 1.45, 0.075), label="")
    fig.text((left + 0.05 + 1.45 + 0.10) / W, 1 - (top + ph + 0.36 + 0.037) / H,
             "Normalized concentration c", fontsize=6.5, color=fs.INK, va="center", ha="left")
    fig.legend(handles=[Line2D([], [], color=fs.ACCENT, lw=1.1, label="Outbreak threshold (c = 0.5)")],
               loc="upper left", bbox_to_anchor=((left + 3.35) / W, 1 - (top + ph + 0.42) / H),
               handlelength=1.8, handletextpad=0.5, borderaxespad=0)
    fs.ink_grey_text(fig)
    fs.save(fig, "si_figS1_fields_v2", formats=("png", "pdf", "svg"))
    return fig


# --------------------------------------------------------------------- Figure S4
def fig_s4():
    """Verification method: hull, bloom mask, containment, and two examples."""
    setup()
    W, left, top, gx, gy = 6.75, 0.47, 0.42, 0.14, 0.48
    pw = (W - left - 0.08 - 2 * gx) / 3
    yb = top + 2 * pw + gy + 0.42      # keeps the colour bar where it was
    fig = plt.figure(figsize=(W, yb + 0.20))
    axes = fs.grid_axes(fig, 2, 3, left=left, top=top, w=pw, h=pw, gx=gx, gy=gy)

    # --- (a)-(c): one partially enclosed mission, same window
    npz = "stat40_gen17d.npz"
    i, _ = pick(npz, 0.75)
    ep, F, fx, fy = load_episode(npz, i)
    x, y = ep[:, 0], ep[:, 1]
    cx, cy, s = window(ep, 2.6 * geometry(ep, F, fx, fy)[0], fx, fy)
    frac, n_in, n_out = score(ep, F, fx, fy)
    print("  (a-c) %s ep%d: C = %d%%" % (npz, i, round(100 * frac)))
    X, Y = np.meshgrid(fx, fy)
    bloom = (F >= 0.5) & ~np.isnan(F)
    near = (np.hypot(X - x.mean(), Y - y.mean()) < 90.0) & bloom
    pts = np.stack([x, y], 1)
    hp = pts[ConvexHull(pts).vertices]
    inside = MplPath(hp).contains_points(np.stack([X[near], Y[near]], 1))
    out_m, in_m = np.zeros_like(near), np.zeros_like(near)
    idx = np.argwhere(near)
    out_m[tuple(idx[~inside].T)] = True
    in_m[tuple(idx[inside].T)] = True

    def base(ax):
        ax.set_xlim(cx - s / 2, cx + s / 2)
        ax.set_ylim(cy - s / 2, cy + s / 2)
        ax.set_aspect("equal", adjustable="box")

    ax = axes[0, 0]                                     # (a) trajectory + convex hull
    base(ax)
    fs.draw_field(ax, F, fx, fy)
    fs.draw_trajectory(ax, x, y)
    fs.draw_hull(ax, x, y)
    fs.draw_spawn(ax, x[0], y[0])
    fs.style_map_axes(ax, step=50.0)
    bar_for(ax, s)
    fs.panel_header(ax, "a", "Trajectory and convex hull", "Full mission track and its hull", **HEAD)

    ax = axes[0, 1]                                     # (b) ground-truth bloom mask
    base(ax)
    cell_layer(ax, F, fx, fy, [(bloom, LIGHT), (near, DARK)])
    fs.draw_scoring_circle(ax, ep)
    fs.style_map_axes(ax, step=50.0)
    bar_for(ax, s)
    fs.panel_header(ax, "b", "Ground-truth bloom mask", "Green: c \u2265 0.5, dark green: $B_{90}$",
                    **HEAD)

    ax = axes[0, 2]                                     # (c) containment
    base(ax)
    cell_layer(ax, F, fx, fy, [(out_m, fs.VERM), (in_m, DARK)])
    ax.add_patch(Polygon(hp, closed=True, facecolor=fs.INK, alpha=0.10, edgecolor=fs.INK,
                         lw=0.8, ls=(0, (3.0, 1.8)), zorder=6))
    fs.style_map_axes(ax, step=50.0)
    bar_for(ax, s)
    fs.panel_header(ax, "c", "Containment",
                    "C = %d / (%d + %d) = %d%%" % (n_in, n_in, n_out, round(100 * frac)), **HEAD)

    # --- (d)-(e): genuine encirclement vs orbit in empty water
    ax = axes[1, 0]
    i, _ = pick(npz, 1.0)
    ep, F, fx, fy, s = full_map(ax, npz, i)
    print("  (d) %s ep%d" % (npz, i))
    fs.panel_header(ax, "d", "Genuine encirclement (gen17d)", compact(ep, F, fx, fy)[0], **HEAD)
    ax = axes[1, 1]
    ep, F, fx, fy, s = full_map(ax, "scr17_gen17f.npz", 1)
    fs.panel_header(ax, "e", "Orbit in empty water (gen17f)", compact(ep, F, fx, fy)[0], **HEAD)

    # --- third cell of row 2: the rule, in words
    ax = axes[1, 2]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.add_patch(Rectangle((0.02, 0.03), 0.96, 0.86, fill=False, ec=fs.GRID, lw=0.6, zorder=0))
    fs.panel_header(ax, "", "Verification rule", None, **HEAD_RULE)
    lines = [
        "1  Convex hull of the complete",
        "    trajectory of a mission",
        "2  Bloom cells (c \u2265 0.5) within",
        "    90 m of the trajectory centroid",
        "    form the reference set $B_{90}$",
        "3  C = |$B_{90}$ \u2229 Hull(\u03c4)| / |$B_{90}$|",
        "4  No bloom contact \u2192 C = 0%",
    ]
    yy = 0.85
    for t in lines:
        ax.text(0.08, yy, t, fontsize=6.2, color=fs.INK, va="top", ha="left", transform=ax.transAxes)
        yy -= 0.082
    handles = [
        Rectangle((0, 0), 1, 1, fc=DARK, ec="none", label="$B_{90}$ cell inside the hull"),
        Rectangle((0, 0), 1, 1, fc=fs.VERM, ec="none", label="$B_{90}$ cell outside the hull"),
        Rectangle((0, 0), 1, 1, fc=fs.LAND, ec=fs.SHORE, lw=0.3, label="Land"),
        Line2D([], [], color=fs.INK, ls=(0, (3.0, 1.8)), lw=0.8, label="Convex hull"),
        Line2D([], [], color=fs.MUTED, lw=0.6, ls=(0, (1, 1.6)), label="Scoring window (90 m)"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.05), fontsize=5.6,
              handlelength=1.3, handletextpad=0.5, labelspacing=0.32, borderaxespad=0)
    fs.edge_tick_labels(axes)
    for ax in axes[1, :2]:
        ax.set_xlabel("x (m)", labelpad=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("y (m)", labelpad=1.5)
    fs.time_legend(fig, (left, yb, 0.85, 0.075), axes)
    fs.map_legend(fig, yb + 0.02, left + 1.15, scoring=False)
    fs.ink_grey_text(fig)
    fs.save(fig, "si_figS4_verification_method_v2", formats=("png", "pdf", "svg"))
    return fig


# ------------------------------------------------------------- map grid (S8, S9)
def overview_grid(panels, name, extra_handles=(), extra_x=4.55):
    """panels = [(npz, i or None, title)]; None picks the typical mission."""
    setup()
    n, ncols, width, left, top, gx, gy = len(panels), 3, 6.75, 0.47, 0.30, 0.14, 0.48
    nrows = -(-n // ncols)
    pw = (width - left - 0.08 - (ncols - 1) * gx) / ncols
    yb = top + nrows * pw + (nrows - 1) * gy + 0.38      # colour bar keeps its place
    fig = plt.figure(figsize=(width, yb + (0.40 if extra_handles else 0.20)))
    axes = fs.grid_axes(fig, nrows, ncols, left=left, top=top, w=pw, h=pw, gx=gx, gy=gy)
    for ax, (npz, i, title), letter in zip(axes.flat, panels, "abcdefghi"):
        if i is None:
            i, vals = typical(npz)
            note = "  [file median %.0f%%, n = %d]" % (100 * np.median(vals), len(vals))
        else:
            note = ""
        ep, F, fx, fy, s = full_map(ax, npz, i)
        txt, frac = compact(ep, F, fx, fy)
        fs.panel_header(ax, letter, title, txt, **HEAD)
        print("  (%s) %s ep%d: %s, window %.0f m%s" % (letter, npz, i, txt, s, note))
    fs.edge_tick_labels(axes)
    for ax in axes[-1]:
        ax.set_xlabel("x (m)", labelpad=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("y (m)", labelpad=1.5)
    fs.time_legend(fig, (left, yb, 0.85, 0.075), axes)
    fs.map_legend(fig, yb + 0.02, left + 1.15, scoring=True)
    if extra_handles:
        W_, H_ = fig.get_size_inches()
        fig.legend(handles=list(extra_handles), loc="upper left",
                   bbox_to_anchor=(left / W_, 1 - (yb + 0.24) / H_), ncol=2,
                   handlelength=1.6, columnspacing=1.2, handletextpad=0.5, borderaxespad=0)
    fs.ink_grey_text(fig)
    fs.save(fig, name, formats=("png", "pdf", "svg"))
    return fig


def fig_s8():
    """gen17d genuine encirclement vs gen17f orbits in empty water."""
    overview_grid([
        ("scr17_gen17d.npz", 0, "gen17d \u00b7 genuine encirclement"),
        ("scr17_gen17d.npz", 2, "gen17d \u00b7 genuine encirclement"),
        ("scr17_gen17d.npz", 3, "gen17d \u00b7 genuine encirclement"),
        ("scr17_gen17f.npz", 1, "gen17f \u00b7 empty-water orbit"),
        ("scr17_gen17f.npz", 2, "gen17f \u00b7 empty-water orbit"),
        ("scr17_gen17f.npz", 0, "gen17f \u00b7 self-rotation"),
    ], "si_figS8_verification_panel_v2")


def fig_s9():
    """Trajectory overview across the refinement lineage."""
    overview_grid([
        ("anim_g6b.npz", None, "gen6b \u00b7 self-rotation"),
        ("anim_g9.npz", None, "gen9 \u00b7 wide circles"),
        ("anim_g10.npz", None, "gen10 \u00b7 tight circling"),
        ("anim_g11.npz", None, "gen11 \u00b7 retrained from scratch"),
        ("anim_g12.npz", None, "gen12 \u00b7 first closed orbits"),
        ("anim_g14e.npz", None, "gen14e \u00b7 dense angular reward"),
        ("final_gen15a.npz", None, "gen15a \u00b7 champion rollouts"),
        ("stat40_gen17d.npz", None, "gen17d \u00b7 boundary-hugging"),
        ("stat_hier_v4.npz", None, "Full system (champB + wrapper)"),
    ], "si_figS9_generation_overview_v2",
        extra_handles=[Line2D([], [], color=ZONE, lw=0.45, ls=(0, (2.2, 1.4)), label="Mapped patch zone"),
                       Line2D([], [], color=fs.INK, lw=1.8, label="Scale bar")])


if __name__ == "__main__":
    want = [a.lower() for a in sys.argv[1:]] or ["s1", "s4", "s8", "s9"]
    if "s1" in want:
        print("--- S1"); fig_s1()
    if "s4" in want:
        print("--- S4"); fig_s4()
    if "s8" in want:
        print("--- S8"); fig_s8()
    if "s9" in want:
        print("--- S9"); fig_s9()
    print("done")
