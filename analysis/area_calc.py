#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""area_calc.py — P3c: compute bloom area/perimeter from trajectory convex hull
and compare with ground-truth bloom measurements."""
import numpy as np
from scipy.spatial import ConvexHull

def analyze_episode(ep_data, field, fx, fy, thr=0.5):
    """Compute trajectory-derived bloom metrics vs ground truth"""
    x, y = ep_data[:, 0], ep_data[:, 1]
    
    # trajectory convex hull
    pts = np.stack([x, y], 1)
    hull = ConvexHull(pts)
    hull_area = hull.volume  # 2D: volume = area
    hull_perim = hull.area   # 2D: area = perimeter (confusing naming)
    
    # ground truth bloom area (count threshold pixels × cell area)
    X, Y = np.meshgrid(fx, fy)
    dx = fx[1] - fx[0]
    dy = fy[1] - fy[0]
    cell_area = dx * dy
    bloom_mask = (field >= thr) & ~np.isnan(field)
    gt_area = bloom_mask.sum() * cell_area
    
    # bloom pixels inside hull (containment)
    from matplotlib.path import Path as MplPath
    poly = MplPath(pts[hull.vertices])
    cx, cy = x.mean(), y.mean()
    near = (np.hypot(X - cx, Y - cy) < 90.0) & bloom_mask
    if near.sum() < 5:
        return None
    inside = poly.contains_points(np.stack([X[near], Y[near]], 1))
    containment = inside.mean()
    enclosed_area = inside.sum() * cell_area
    
    # estimated area error
    area_error = abs(enclosed_area - gt_area) / max(gt_area, 1)
    
    return {
        'hull_area': hull_area,
        'hull_perimeter': hull_perim,
        'gt_bloom_area': gt_area,
        'enclosed_bloom_area': enclosed_area,
        'containment': containment,
        'area_error': area_error,
        'n_bloom_pixels': int(bloom_mask.sum()),
        'n_enclosed': int(inside.sum()),
    }


def main():
    import glob
    import json
    
    results = {}
    
    # analyze gen17d evaluation data (already have this)
    for path in sorted(glob.glob('/root/dual_rssm_data/scr17_*.npz')):
        name = path.split('/')[-1].replace('.npz', '')
        z = np.load(path)
        ep_results = []
        for i in range(4):
            e = z[f'ep{i}']
            f = z.get(f'f{i}')
            if f is None:
                continue
            r = analyze_episode(e, f, z['fx'], z['fy'])
            if r:
                r['episode'] = i
                ep_results.append(r)
        if ep_results:
            results[name] = ep_results
    
    # also analyze ablation data
    for path in sorted(glob.glob('/root/dual_rssm_data/abl_*.npz')):
        name = path.split('/')[-1].replace('.npz', '')
        z = np.load(path)
        ep_results = []
        for i in range(4):
            e = z[f'ep{i}']
            f = z.get(f'f{i}')
            if f is None:
                continue
            r = analyze_episode(e, f, z['fx'], z['fy'])
            if r:
                r['episode'] = i
                ep_results.append(r)
        if ep_results:
            results[name] = ep_results
    
    # print summary
    print(f"{'Method':<25} {'Ep':>3} {'Hull Area(m²)':>13} {'GT Area(m²)':>12} "
          f"{'Enclosed(m²)':>13} {'Contain':>8} {'Area Err':>9} {'Perim(m)':>9}")
    print("-" * 95)
    for name, eps in sorted(results.items()):
        for r in eps:
            print(f"{name:<25} {r['episode']:>3} {r['hull_area']:>13.0f} "
                  f"{r['gt_bloom_area']:>12.0f} {r['enclosed_bloom_area']:>13.0f} "
                  f"{r['containment']:>8.1%} {r['area_error']:>9.1%} "
                  f"{r['hull_perimeter']:>9.0f}")
    
    # compute mean±std per method
    print("\n===== SUMMARY (mean ± std) =====")
    print(f"{'Method':<25} {'Containment':>15} {'Area Error':>15}")
    print("-" * 55)
    for name, eps in sorted(results.items()):
        conts = [r['containment'] for r in eps]
        errs = [r['area_error'] for r in eps]
        print(f"{name:<25} {np.mean(conts):>7.1%} ± {np.std(conts):>5.1%} "
              f"{np.mean(errs):>7.1%} ± {np.std(errs):>5.1%}")
    
    # save as JSON
    with open('/root/dual_rssm_data/area_analysis.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print('\nsaved /root/dual_rssm_data/area_analysis.json')


if __name__ == '__main__':
    main()
