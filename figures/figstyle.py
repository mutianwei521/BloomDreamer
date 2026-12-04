"""figstyle.py — shared publication style for the BloomDreamer (ES&T) figures.

Everything is sized at final print size: double column = 6.75 in (17.15 cm),
Arial, 6–9 pt text.  All trajectory maps share one light "lake chart" look:
pale water -> green bloom (concentration c), warm-red threshold contour
(c = 0.5), tan land, time-graded trajectory with a white casing, dashed
convex hull and a white star for the spawn point.

Containment numbers reuse the authors' rule from the original render scripts
(`enclose()`: bloom cells within 90 m of the trajectory centroid that fall
inside the trajectory's convex hull; < 5 cells -> 0 %, "no bloom contact").
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgb  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "bloom_env_out" / "results_final"
FIGDIR = ROOT / "docs" / "figures"
VECDIR = FIGDIR / "vector"

# ----------------------------------------------------------------- palette
INK = "#1f2a37"          # text / hull
MUTED = "#5f6b7a"        # secondary text
GRID = "#d9dee5"
ACCENT = "#d8433b"       # bloom threshold contour (c = 0.5)
LAND = "#ebe4d6"         # lake bed / shore
SHORE = "#a89f8c"        # shoreline stroke
# Okabe–Ito (colour-blind safe) for categorical data
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
VERM, PURPLE, SKY, PINK = "#D55E00", "#9b6bb3", "#56B4E9", "#CC79A7"
CAT = [BLUE, ORANGE, GREEN, VERM, PURPLE, SKY]

BLOOM = LinearSegmentedColormap.from_list("bloom", [
    (0.00, "#f4fafc"),   # clear water
    (0.12, "#dcf0f2"),   # eutrophic background level
    (0.30, "#bfe6cf"),
    (0.50, "#86cd7b"),   # outbreak threshold
    (0.75, "#3fa65a"),
    (1.00, "#146b36"),   # bloom core
])
TRAJ = LinearSegmentedColormap.from_list("traj", [
    "#27359a", "#5a3aa6", "#a2389a", "#dc4a6c", "#f0803c", "#f6b23b",
])


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6.5,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#8a94a3", "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600, "figure.dpi": 150,
        "svg.fonttype": "none",
    })


# ----------------------------------------------------------- data helpers
def load_episode(npz: str, i: int):
    z = np.load(DATA / npz, allow_pickle=False)
    return z[f"ep{i}"], z[f"f{i}"], z["fx"], z["fy"]


def path_length(ep) -> float:
    return float(np.hypot(np.diff(ep[:, 0]), np.diff(ep[:, 1])).sum())


def containment(ep, F, fx, fy) -> float:
    """Authors' enclosure metric (fraction in [0, 1]); nan = no bloom contact."""
    x, y = ep[:, 0], ep[:, 1]
    X, Y = np.meshgrid(fx, fy)
    pts = np.stack([x, y], 1)
    poly = MplPath(pts[ConvexHull(pts).vertices])
    near = (np.hypot(X - x.mean(), Y - y.mean()) < 90.0) & (F >= 0.5) & ~np.isnan(F)
    if near.sum() < 5:
        return float("nan")
    return float(poly.contains_points(np.stack([X[near], Y[near]], 1)).mean())


def fmt_metrics(ep, F, fx, fy) -> tuple[str, float]:
    frac = containment(ep, F, fx, fy)
    if frac != frac:
        return f"Containment 0% (no bloom contact) · Path {path_length(ep):.0f} m", 0.0
    return (f"Containment {frac * 100:.0f}% · Path {path_length(ep):.0f} m",
            frac * 100)


# ------------------------------------------------------------ map drawing
def upsample_field(F, factor: int = 12, shore_sigma: float = 1.6):
    """Smooth (cubic) up-sampling of the coarse snapshot; the blocky land mask
    is blurred first so the staircase becomes a natural-looking shoreline."""
    land = np.isnan(F)
    filled = np.array(F, dtype=float)
    if land.any():
        idx = distance_transform_edt(land, return_distances=False, return_indices=True)
        filled = filled[tuple(idx)]
    filled = np.nan_to_num(filled)
    fs = zoom(filled, factor, order=3, mode="nearest")
    fs = gaussian_filter(fs, sigma=0.55 * factor, mode="nearest")
    fs = np.clip(fs, 0, 1)
    land_f = gaussian_filter(land.astype(float), shore_sigma, mode="nearest")
    lz = zoom(land_f, factor, order=1, mode="nearest") > 0.5
    fs[lz] = np.nan
    return fs, lz


def draw_field(ax, F, fx, fy, factor: int = 12, threshold: float = 0.5,
               show_contour: bool = True):
    fs, lz = upsample_field(F, factor)
    ny, nx = F.shape
    dx, dy = (fx[-1] - fx[0]) / (nx - 1), (fy[-1] - fy[0]) / (ny - 1)
    extent = (fx[0] - dx / 2, fx[-1] + dx / 2, fy[0] - dy / 2, fy[-1] + dy / 2)
    rgba = BLOOM(Normalize(0, 1)(np.nan_to_num(fs)))
    rgba[lz] = list(to_rgb(LAND)) + [1.0]
    rgba[np.isnan(fs)] = [1, 1, 1, 0]
    ax.imshow(rgba, origin="lower", extent=extent, interpolation="bilinear",
              zorder=0)
    if lz.any():
        ax.contour(np.linspace(extent[0], extent[1], fs.shape[1]),
                   np.linspace(extent[2], extent[3], fs.shape[0]),
                   lz.astype(float), levels=[0.5], colors=SHORE,
                   linewidths=0.6, zorder=1)
    if show_contour and (np.nan_to_num(fs) >= threshold).any():
        ax.contour(np.linspace(extent[0], extent[1], fs.shape[1]),
                   np.linspace(extent[2], extent[3], fs.shape[0]),
                   np.nan_to_num(fs), levels=[threshold], colors=ACCENT,
                   linewidths=0.9, zorder=2)


def draw_trajectory(ax, x, y, lw: float = 1.15, stride: int = 2, cmap=TRAJ,
                    zorder: int = 5):
    """Time-graded trajectory with a white casing so overlapping laps read."""
    pts = np.column_stack([x, y])[::stride]
    if len(pts) < 2:
        return None
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    t = np.linspace(0, 1, len(pts))
    casing = LineCollection(segs, colors="white", linewidths=lw + 1.7,
                            alpha=0.9, zorder=zorder - 0.5,
                            capstyle="round", joinstyle="round")
    line = LineCollection(segs, cmap=cmap, linewidths=lw, zorder=zorder,
                          capstyle="round", joinstyle="round")
    line.set_array(0.5 * (t[:-1] + t[1:]))
    ax.add_collection(casing)
    ax.add_collection(line)
    ax.update_datalim(pts)
    return line


def draw_hull(ax, x, y, zorder: int = 6):
    pts = np.column_stack([x, y])
    v = np.append(ConvexHull(pts).vertices, ConvexHull(pts).vertices[0])
    ax.plot(pts[v, 0], pts[v, 1], ls=(0, (3.0, 1.8)), color=INK, lw=0.8,
            zorder=zorder)


def draw_spawn(ax, x0, y0, zorder: int = 8):
    ax.plot(x0, y0, marker="*", ms=7.5, mfc="white", mec=INK, mew=0.8,
            ls="none", zorder=zorder)


def draw_scoring_circle(ax, ep, radius: float = 90.0, zorder: int = 3):
    """Dotted 90-m scoring window around the trajectory centroid (Eq. 3)."""
    ax.add_patch(plt.Circle((ep[:, 0].mean(), ep[:, 1].mean()), radius,
                            fill=False, ec=MUTED, lw=0.6, ls=(0, (1, 1.6)),
                            zorder=zorder))


# --------------------------------------------------------- map panel glue
def window_for(ep, side: float, fx, fy, pad: float = 1.0):
    """Square window of `side` m around the trajectory's convex hull (clamped
    to the mapped domain).  Grows if the hull does not fit."""
    pts = np.column_stack([ep[:, 0], ep[:, 1]])
    v = ConvexHull(pts).vertices
    x0, x1, y0, y1 = pts[v, 0].min(), pts[v, 0].max(), pts[v, 1].min(), pts[v, 1].max()
    s = max(side, (x1 - x0) * pad + 40, (y1 - y0) * pad + 40)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = s / 2
    xmin, xmax, ymin, ymax = fx[0], fx[-1], fy[0], fy[-1]
    # keep the window inside the mapped domain, but never clip the trajectory
    if x1 - x0 < xmax - xmin:
        cx = min(max(cx, xmin + half), xmax - half)
    cy = min(max(cy, ymin + half), ymax - half) if y1 - y0 < ymax - ymin else cy
    return cx, cy, s


def map_panel(ax, npz, i, side: float = 300.0, contour: bool = True,
              show_hull: bool = True, scoring_circle: bool = False,
              traj_kw=None):
    ep, F, fx, fy = load_episode(npz, i)
    x, y = ep[:, 0], ep[:, 1]
    cx, cy, s = window_for(ep, side, fx, fy)
    ax.set_xlim(cx - s / 2, cx + s / 2)
    ax.set_ylim(cy - s / 2, cy + s / 2)
    ax.set_aspect("equal", adjustable="box")
    draw_field(ax, F, fx, fy, show_contour=contour)
    if scoring_circle:
        draw_scoring_circle(ax, ep)
    draw_trajectory(ax, x, y, **(traj_kw or {}))
    if show_hull:
        draw_hull(ax, x, y)
    draw_spawn(ax, x[0], y[0])
    style_map_axes(ax)
    text, pct = fmt_metrics(ep, F, fx, fy)
    return dict(ep=ep, F=F, fx=fx, fy=fy, metrics=text, pct=pct,
                path=path_length(ep), window=(cx, cy, s))


def style_map_axes(ax, step: float = 100.0):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#8a94a3")
        sp.set_linewidth(0.6)
    ax.tick_params(labelsize=6, length=2.4, width=0.6, pad=1.5)
    ax.set_xticks(np.arange(np.ceil(ax.get_xlim()[0] / step) * step,
                            ax.get_xlim()[1] + 1e-6, step))
    ax.set_yticks(np.arange(np.ceil(ax.get_ylim()[0] / step) * step,
                            ax.get_ylim()[1] + 1e-6, step))


# ------------------------------------------------------- layout utilities
def grid_axes(fig, nrows, ncols, *, left, top, w, h, gx, gy):
    """Axes placed by inches from the top-left corner of the figure."""
    W, H = fig.get_size_inches()
    axes = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            x = left + c * (w + gx)
            y = top + r * (h + gy)
            axes[r, c] = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    return axes


def add_axes_in(fig, x, y, w, h):
    """Single axes placed by inches from the top-left corner of the figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def clean_axes(ax, grid_axis: str | None = "y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a94a3")
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    ax.tick_params(length=2.4, width=0.6, pad=1.5)


def header(ax, letter: str, title: str, subtitle: str | None = None,
           color: str = INK, subcolor: str = MUTED):
    """'(A) Title' bold line above the axes, optional muted subtitle."""
    tr = lambda dx, dy: ax.transAxes + ScaledTranslation(  # noqa: E731
        dx / 72, dy / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter, transform=tr(-4.5, 7.5), ha="right", va="bottom",
            fontsize=9, fontweight="bold", color=INK)
    ax.text(0, 1, title, transform=tr(1, 7.5), ha="left", va="bottom",
            fontsize=7.5, fontweight="bold", color=color)
    if subtitle:
        ax.text(0, 1, subtitle, transform=tr(1, 0.5), ha="left", va="bottom",
                fontsize=6.5, color=subcolor)


def panel_header(ax, letter: str, title: str, subtitle: str | None = None, size: float = 6.5,
                 indent: float = 9.0, gap: float = 5.0, pitch: float = 1.35, color: str = INK):
    """Panel header flush with the top-left corner of the axes, one font size throughout:
    the bold letter and the bold title share a baseline, the subtitle starts under
    the title.  `indent` points separate letter and title; the subtitle baseline
    sits `gap` points above the top of the axes and the title baseline a further
    `pitch` x size points higher."""
    tr = lambda dx, dy: ax.transAxes + ScaledTranslation(  # noqa: E731
        dx / 72, dy / 72, ax.figure.dpi_scale_trans)
    dy = gap + (size * pitch if subtitle else 0.0)
    ax.text(0, 1, letter, transform=tr(0, dy), ha="left", va="baseline",
            fontsize=size, fontweight="bold", color=color)
    ax.text(0, 1, title, transform=tr(indent, dy), ha="left", va="baseline",
            fontsize=size, fontweight="bold", color=color)
    if subtitle:
        ax.text(0, 1, subtitle, transform=tr(indent, gap), ha="left", va="baseline",
                fontsize=size, fontweight="normal", color=color)


def edge_tick_labels(axes):
    """Tick labels only on the left column / bottom row of a map grid."""
    nr, nc = axes.shape
    for r in range(nr):
        for c in range(nc):
            ax = axes[r, c]
            ax.tick_params(labelleft=(c == 0), labelbottom=(r == nr - 1))


def time_legend(fig, rect_in, axes, label="Mission time"):
    """Small horizontal colour bar (start -> end) placed by inches."""
    W, H = fig.get_size_inches()
    x, y, w, h = rect_in
    cax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    sm = plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=TRAJ)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["start", "end"], fontsize=6)
    cb.ax.tick_params(length=0, pad=1.5)
    cb.outline.set_visible(False)
    for sp in cb.ax.spines.values():
        sp.set_visible(False)
    cax.set_title(label, fontsize=6.5, color=MUTED, pad=2)
    return cb


def map_legend(fig, y_in, x_in: float, scoring: bool = False):
    handles = [
        Line2D([], [], color=INK, ls=(0, (3.0, 1.8)), lw=0.9, label="Convex hull"),
        Line2D([], [], color=ACCENT, lw=1.1, label="Outbreak threshold (c = 0.5)"),
        Line2D([], [], marker="*", ms=7.5, mfc="white", mec=INK, mew=0.8,
               ls="none", label="Spawn"),
    ]
    if scoring:
        handles.append(Line2D([], [], color=MUTED, lw=0.6, ls=(0, (1, 1.6)),
                              label="Scoring window (90 m)"))
    W, H = fig.get_size_inches()
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(
        x_in / W, 1 - y_in / H), ncol=len(handles), handlelength=1.6,
        columnspacing=1.2, handletextpad=0.5, borderaxespad=0)


def ink_grey_text(fig, grey=MUTED, color=INK) -> int:
    """Turn every grey (MUTED) text of a finished figure into near-black text.

    Lines and markers keep their colour.  Returns the number of texts changed."""
    n = 0
    for t in fig.findobj(Text):
        if to_hex(t.get_color()) == to_hex(grey):
            t.set_color(color)
            n += 1
    return n


def save(fig, name: str, formats=("png", "pdf")):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    VECDIR.mkdir(parents=True, exist_ok=True)
    out = []
    for f in formats:
        p = (FIGDIR if f == "png" else VECDIR) / f"{name}.{f}"
        fig.savefig(p, dpi=600, facecolor="white")
        out.append(p)
    plt.close(fig)
    print("saved:", *[str(p.relative_to(ROOT)) for p in out])


def map_grid(panels, name, side=260.0, ncols=3, scoring=True, width=6.75,
             left=0.47, top=0.30, gx=0.14, gy=0.42, ink=False, formats=("png", "pdf"),
             bottom=0.64, legend_dy=0.44, head=None):
    """Rows x `ncols` map panels of equal scale.  `panels` = [(npz, ep, title)].
    ink=True turns the grey panel subtitles and the colour-bar title into near-black text.
    head = a header function (default: the legacy `header`); `bottom` is the margin
    under the last row and `legend_dy` the distance from that row to the colour bar."""
    n = len(panels)
    nrows = -(-n // ncols)
    pw = (width - left - 0.08 - (ncols - 1) * gx) / ncols
    H = top + nrows * pw + (nrows - 1) * gy + bottom
    fig = plt.figure(figsize=(width, H))
    axes = grid_axes(fig, nrows, ncols, left=left, top=top, w=pw, h=pw, gx=gx, gy=gy)
    letters = "abcdefghijklmnopqrstuvwxyz"
    for ax, (npz, i, title), letter in zip(axes.flat, panels, letters):
        info = map_panel(ax, npz, i, side=side, scoring_circle=scoring)
        (head or header)(ax, letter, title, info["metrics"])
        print(f"  ({letter}) {npz} ep{i}: {info['metrics']}  window {info['window'][2]:.0f} m")
    edge_tick_labels(axes)
    for ax in axes[-1]:
        ax.set_xlabel("x (m)", labelpad=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("y (m)", labelpad=1.5)
    yb = top + nrows * pw + (nrows - 1) * gy + legend_dy
    time_legend(fig, (left, yb, 0.85, 0.075), axes)
    map_legend(fig, yb + 0.02, left + 1.15, scoring=scoring)
    if ink:
        print(f"  grey texts turned to ink: {ink_grey_text(fig)}")
    save(fig, name, formats=formats)
    return fig


def map_panel_custom(ax, ep, F, fx, fy, cx, cy, side, scoring_circle=True,
                     show_hull=True):
    """Map panel with an explicit square window (used when the hull is huge)."""
    x, y = ep[:, 0], ep[:, 1]
    ax.set_xlim(cx - side / 2, cx + side / 2)
    ax.set_ylim(cy - side / 2, cy + side / 2)
    ax.set_aspect("equal", adjustable="box")
    draw_field(ax, F, fx, fy)
    if scoring_circle:
        draw_scoring_circle(ax, ep)
    draw_trajectory(ax, x, y)
    if show_hull:
        draw_hull(ax, x, y)
    draw_spawn(ax, x[0], y[0])
    style_map_axes(ax)
    return fmt_metrics(ep, F, fx, fy)


def overview_inset(ax, ep, F, fx, fy, window, rect=(0.575, 0.775, 0.405, 0.131)):
    """Tiny full-extent map: whole field, full trajectory and the main window."""
    axi = ax.inset_axes(rect)
    x, y = ep[:, 0], ep[:, 1]
    x0, x1 = min(fx[0], x.min()) - 40, max(fx[-1], x.max()) + 40
    y0, y1 = fy[0], fy[-1]
    axi.set_xlim(x0, x1)
    axi.set_ylim(y0, y1)
    axi.set_aspect("equal", adjustable="box")
    draw_field(axi, F, fx, fy, factor=3, show_contour=False)
    axi.add_patch(plt.Rectangle((fx[0], fy[0]), fx[-1] - fx[0], fy[-1] - fy[0],
                                fill=False, ec="#7a8696", lw=0.4))
    cx, cy, s = window
    axi.add_patch(plt.Rectangle((cx - s / 2, cy - s / 2), s, s, fill=False,
                                ec=ACCENT, lw=0.6, zorder=9))
    draw_trajectory(axi, x, y, lw=0.6, stride=12, zorder=6)
    axi.plot(x[0], y[0], marker="*", ms=3.2, mfc="white", mec=INK, mew=0.5,
             ls="none", zorder=8)
    axi.set_xticks([])
    axi.set_yticks([])
    for sp in axi.spines.values():
        sp.set_edgecolor("#7a8696")
        sp.set_linewidth(0.5)
    axi.set_facecolor("white")
    return axi


def concentration_legend(fig, rect_in, label="Normalized concentration c"):
    W, H = fig.get_size_inches()
    x, y, w, h = rect_in
    cax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    sm = plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=BLOOM)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal",
                      ticks=[0, 0.12, 0.5, 1.0])
    cb.set_ticklabels(["0", "0.12", "0.5", "1"], fontsize=6)
    cb.ax.tick_params(length=0, pad=1.5)
    cb.outline.set_visible(False)
    cax.set_title(label, fontsize=6.5, color=MUTED, pad=2)
    # mark the outbreak threshold on the bar
    cb.ax.plot([0.5, 0.5], [-0.4, 1.4], color=ACCENT, lw=1.0, clip_on=False,
               transform=cb.ax.transAxes, zorder=5)
    return cb
