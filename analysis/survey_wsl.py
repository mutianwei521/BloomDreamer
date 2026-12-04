#!/usr/bin/env python3
"""survey_wsl.py - READ ONLY. Lists every .npz under /root/dual_rssm_data with
its keys, episode count and array shapes, so that archived missions can be
picked for figures."""
import glob, os, re, sys
import numpy as np
root = '/root/dual_rssm_data'
rows = []
for f in sorted(glob.glob(root + '/**/*.npz', recursive=True)):
    try:
        z = np.load(f, allow_pickle=False)
    except Exception as e:
        print('ERR', f, e); continue
    keys = z.files
    eps = sorted([k for k in keys if re.fullmatch(r'ep\d+', k)], key=lambda s: int(s[2:]))
    fs = [k for k in keys if re.fullmatch(r'f\d+', k)]
    shapes = {}
    for k in keys:
        a = z[k]
        shapes.setdefault((a.ndim, a.shape[-1] if a.ndim > 1 else a.shape[0] if a.ndim else 0), []).append(k)
    desc = ' '.join('%s x%d%s' % (list(k)[0] if len(k) < 4 else list(k)[0] + '..' + list(k)[-1], len(k), k_shape) for k, k_shape in [])
    other = [k for k in keys if not re.fullmatch(r'(ep|f)\d+', k)]
    epshape = z[eps[0]].shape if eps else None
    fshape = z[fs[0]].shape if fs else None
    print('%-46s ep=%2d %s f=%2d %s other=%s %s' % (
        os.path.relpath(f, root), len(eps), epshape, len(fs), fshape, other[:8],
        {k: z[k].shape for k in other[:4]}))
