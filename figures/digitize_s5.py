"""Digitise the original Figure S5 (world-model prediction accuracy) PNG.

The numeric arrays behind the original panel were never saved; this recovers
the mean line and the IQR band per horizon step from the rendered figure
(tick-mark calibration) and cross-checks the result against Table S9.
Writes scripts/figures/data/s5_world_model.json for make_figS5.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "figures" / "legacy_original" / "si_figS5_world_model.png"
OUT = Path(__file__).resolve().parent / "data" / "s5_world_model.json"

LINE = np.array([34, 211, 238])          # '#22D3EE'
BAND = np.array([188, 241, 249])         # same colour, alpha 0.3 on white
BAND_GRID = np.array([185, 230, 236])    # grid line seen through the band


def close(px, col, tol):
    return np.abs(px.astype(float) - col).sum(-1) <= tol


def clusters(idx):
    out = []
    for v in idx:
        if out and v - out[-1][-1] <= 2:
            out[-1].append(v)
        else:
            out.append([v])
    return [float(np.mean(c)) for c in out]


def digitise(img, xl, xr, yt, yb, yvals):
    dark = img.sum(-1) < 300
    # y tick marks: dark pixels just left of the left spine
    yticks = np.array(clusters(np.flatnonzero(dark[yt - 5:yb + 6, xl - 9:xl - 3].any(1)))) + (yt - 5)
    # x tick marks: dark pixels just below the bottom spine
    xticks = np.array(clusters(np.flatnonzero(dark[yb + 3:yb + 9, xl - 5:xr + 6].any(0)))) + (xl - 5)
    assert len(yticks) == len(yvals), (len(yticks), yvals)
    assert len(xticks) == 7, len(xticks)
    py = np.polyfit(yticks, yvals, 1)                      # row -> value
    px = np.polyfit(xticks, [2, 4, 6, 8, 10, 12, 14], 1)   # col -> step
    inner = img[yt + 2:yb - 1, xl + 2:xr - 1]
    band = (close(inner, BAND, 26) | close(inner, BAND_GRID, 20)
            | close(inner, LINE, 90) | close(inner, [223, 223, 223], 12))
    line = close(inner, LINE, 45)
    mean, lo, hi = (np.full(15, np.nan) for _ in range(3))
    for step in range(1, 16):
        c = int(round((step - px[1]) / px[0])) - (xl + 2)
        rr = np.flatnonzero(band[:, c - 1:c + 2].any(1))
        if len(rr) == 0:
            continue
        lr = np.flatnonzero(line[:, c - 1:c + 2].any(1))
        lr = lr[(lr >= rr.min()) & (lr <= rr.max())]
        pick = np.median(lr) if len(lr) else (rr.min() + rr.max()) / 2
        mean[step - 1] = np.polyval(py, pick + yt + 2)
        lo[step - 1] = np.polyval(py, rr.max() + yt + 2)   # rows grow downwards
        hi[step - 1] = np.polyval(py, rr.min() + yt + 2)
    return mean, lo, hi


def main():
    img = np.asarray(Image.open(SRC).convert("RGB"))
    scan = digitise(img, 120, 895, 130, 614, [0.110, 0.105, 0.100, 0.095, 0.090, 0.085, 0.080])
    vel = digitise(img, 995, 1770, 130, 614, [0.6, 0.5, 0.4, 0.3, 0.2])
    out = {}
    for name, (mean, lo, hi) in (("scan", scan), ("velocity", vel)):
        out[name] = {"step": list(range(1, 16)), "mean": mean.tolist(),
                     "q25": lo.tolist(), "q75": hi.tolist()}
        print(f"{name:9s} mean:", np.round(mean, 4))
        print(f"{'':9s} q25 :", np.round(lo, 4))
        print(f"{'':9s} q75 :", np.round(hi, 4))
    ref = {"scan": [0.091, 0.091, 0.089, 0.092], "velocity": [0.339, 0.329, 0.325, 0.332]}
    for k, r in ref.items():
        got = [out[k]["mean"][i] for i in (0, 4, 9, 14)]
        print(f"check {k:9s}: digitised {np.round(got, 4)}  vs Table S9 {r}  "
              f"max |diff| = {np.abs(np.array(got) - r).max():.4f}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
