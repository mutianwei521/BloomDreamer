import numpy as np
T = np.load('/root/dual_rssm_data/datasetT.npz', allow_pickle=True)
U = np.load('/root/dual_rssm_data/datasetU.npz', allow_pickle=True)
print('T keys:', sorted(T.files), 'obs', T['obs'].shape, 'eps', len(set(T['episode'])) if 'episode' in T else '?')
print('U keys:', sorted(U.files), 'obs', U['obs'].shape, 'eps', len(set(U['episode'])) if 'episode' in U else '?')
assert T['obs'].shape[1] == U['obs'].shape[1], 'obs dim mismatch'
merged = {}
for k in T.files:
    merged[k] = np.concatenate([T[k], U[k]], axis=0)
np.savez('/root/dual_rssm_data/datasetTU.npz', **merged)
print('merged ->', merged['obs'].shape)
