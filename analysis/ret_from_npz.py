import numpy as np
for name in ['stat20_champB', 'stat20_gen17d']:
    z = np.load(f'/root/dual_rssm_data/{name}.npz')
    rs = [z[f'ep{i}'][-1, 4] / len(z[f'ep{i}']) for i in range(20)
          if f'ep{i}' in z.files]
    print(name, len(rs), 'ret/step %.2f +- %.2f' % (np.mean(rs), np.std(rs)),
          'pos eps:', sum(1 for r in rs if r > 0))
z = np.load('/root/dual_rssm_data/stat_hier_v4.npz')
rs = [z[f'ep{i}'][-1, 4] for i in range(20) if f'ep{i}' in z.files]
print('v4 wrapper: col check', rs[:2])
