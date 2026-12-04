import numpy as np
T = np.load('/root/dual_rssm_data/datasetT.npz', allow_pickle=True)
U = np.load('/root/dual_rssm_data/datasetU.npz', allow_pickle=True)
maxT = float(T['episode'].max())
U2 = {k: v.copy() for k, v in U.items()}
U2['episode'] = U['episode'] + maxT + 1.0
merged = {k: np.concatenate([T[k], U2[k]], axis=0) for k in T.files}
np.savez('/root/dual_rssm_data/datasetTU.npz', **merged)
ep, rew = merged['episode'], merged['rewards']
ids = np.unique(ep)
rets = [float(rew[ep == i].sum()) for i in ids]
print('groups', len(ids), 'steps/group set',
      sorted(set(int((ep == i).sum()) for i in ids)))
print('min ret %.0f max %.0f below-60k: %d' % (min(rets), max(rets),
      sum(1 for r in rets if r < -60000)))
