import numpy as np
d = np.load('/root/dual_rssm_data/datasetTU.npz', allow_pickle=True)
ep, rew = d['episode'], d['rewards']
ids = np.unique(ep)
print('episode ids:', ids.min(), '-', ids.max(), 'count', len(ids))
rets = [(i, float(rew[ep == i].sum()), int((ep == i).sum())) for i in ids]
for i, r, n in rets[:8]:
    print(f'ep{i}: ret {r:.0f} steps {n}')
print('min ret', min(r for _, r, _ in rets), 'max', max(r for _, r, _ in rets))
print('below -60000:', sum(1 for _, r, _ in rets if r < -60000))
