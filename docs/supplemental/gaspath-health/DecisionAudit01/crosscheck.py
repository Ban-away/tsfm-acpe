"""Second pass, from the published physical limits and unrounded block sums.
Run from the same restricted project root as decisions.py.
"""
from pathlib import Path
from collections import Counter
import csv
import numpy as np

assert __debug__
root=Path(__file__).resolve().parent
def read(f):
    with f.open(encoding='utf-8-sig') as src:
        return list(csv.DictReader(src))
limits={r['model']: [float(r[y]) for y in ('boundN','boundP','boundT')]
        for r in read(Path('reports/s55_codex/limits.csv'))}
rows=read(root/'disagreement.csv')
assert len(rows)==12
for label in ['original','other']:
    with np.load('runs/s55_codex/'+label+'.npz') as x:
        long=x['phase']==2
        def alarm(name):
            if 'blocks_'+name in x.files:
                v=x['blocks_'+name][long]
                return {i for i,a in enumerate(v) if any(
                    abs(sum(a[:,k])) > 30*lim for k,lim in enumerate(limits[name]))}
            raw=x[name][long]
            return {i for i,z in enumerate(raw) if any(abs(y)>l for y,l in zip(z,limits[name]))}
        A=alarm('parallel_pre')
        group=x['g'][long]
        active=set(np.flatnonzero(x['active'][long]))
        all_ids=set(range(len(group)))
        for method in ['tcn_ensemble','history_tail','rand_ensemble']:
            B=alarm(method)
            for scope,U in [('all',all_ids),('active',active)]:
                row,=[r for r in rows if (r['clock'],r['scope'],r['control'])==(label,scope,method)]
                cnt=Counter(group[i] for i in U)
                cross=(A^B)&U
                vector=[len(A&B&U),len((A-B)&U),len((B-A)&U),len(U-(A|B)),len(cross),
                        len({group[i] for i in cross}),-len((B-A)&U),len((A-B)&U)]
                assert vector==[int(row[c]) for c in
                       'both A_only B_only neither differ segments_differ tp_min tp_max'.split()]
                bound=sum(1/cnt[group[i]] for i in cross)*100/len(cnt)
                assert abs(bound-float(row['abs_err_rate_bound_pp']))<1e-12
print('Verified all 12 rows by set operations using thresholds in physical units.')
