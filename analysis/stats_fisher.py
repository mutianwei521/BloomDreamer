from scipy import stats
# success counts (>=50% containment)
tabs = {
 'sysB vs gen17d': ([16, 4], [11, 9]),
 'sysJ vs gen17d': ([17, 3], [11, 9]),
 'pooled(33/40) vs gen17d': ([33, 7], [11, 9]),
 'sysB vs expert': ([16, 4], [17, 3]),
}
for k, (a, b) in tabs.items():
    table = [a, b]
    odds, p = stats.fisher_exact(table)
    print(f'{k}: Fisher p={p:.4f}')
