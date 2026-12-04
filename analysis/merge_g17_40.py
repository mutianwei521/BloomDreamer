import numpy as np
a = np.load('/root/dual_rssm_data/stat20_gen17d.npz')
b = np.load('/root/dual_rssm_data/stat20b_gen17d.npz')
out = {}
n = 0
for k in a.files:
    if k.startswith('ep'):
        out[k] = a[k]
        n += 1
for k in b.files:
    if k.startswith('ep'):
        out[f'ep{n}'] = b[k]
        n += 1
for k in ('fx', 'fy'):
    if k in a.files:
        out[k] = a[k]
# field snapshots carry per-ep names f{i}
for k in a.files:
    if k.startswith('f') and k != 'fx' and k != 'fy':
        out[k] = a[k]
for k in b.files:
    if k.startswith('f') and k != 'fx' and k != 'fy':
        out[f'f{n - len([x for x in b.files if x.startswith("f") and x not in ("fx","fy")]) + int(k[1:])}'] = b[k]
np.savez('/root/dual_rssm_data/stat40_gen17d.npz', **out)
print('merged episodes:', n)
