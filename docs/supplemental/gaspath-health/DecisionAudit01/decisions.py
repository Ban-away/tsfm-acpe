"""Recompute fixed binary decisions and their exact disagreement. No refitting.
Run from the authorized project root. Output is aggregated and unlabelled.
"""
from pathlib import Path
import csv
from itertools import product
import numpy as np

assert __debug__
s = Path("runs/s55_codex")
prior = Path("reports/s55_codex")
here = Path(__file__).resolve().parent
main = 'parallel_pre'
methods = (main, 'tcn_ensemble', 'history_tail', 'rand_ensemble')
read = lambda name: list(csv.DictReader((prior / name).open(encoding='utf-8-sig')))
metrics = {(r['clock'],r['subset'],r['model']):r for r in read('metrics.csv')}
limits = {r['model']:r for r in read('limits.csv')}
seal = np.load(s/'sealed.npz')
master = np.load('runs/anchor01/starts.npz')
parts = [set(master['g'][master['p']==j]) for j in range(4)]
assert list(map(len,parts)) == [27,17,30,30] and parts[2] == parts[3]
assert sum(map(len,parts[:3])) == len(set.union(*parts))
assert np.diff(np.sort(master['t'])).min() >= 800
assert all(master['t'][master['p']==j].max()+800 <= master['t'][master['p']==j+1].min()
           for j in (0,1))
rows = []
for clock,base,j in [('original','episodes',2),('other','offset',3)]:
    arc = np.load(s/(clock+'.npz'))
    ref = np.load('runs/s46_codex/'+base+'.npz')
    assert str(arc['src']) == str(seal['src'])
    keep = arc['phase']==2
    index = arc['i'][keep]
    assert np.array_equal(index,np.flatnonzero(ref['p']==2))
    group, active = arc['g'][keep],arc['active'][keep]
    assert np.array_equal(ref['g'][index],group) and np.array_equal(ref['active'][index],active)
    assert np.array_equal(master['g'][master['p']==j],group)
    assert np.array_equal(master['t'][master['p']==j],ref['t'][index])
    alarm = {}
    for name in methods:
        bound = seal['bounds'][list(seal['method']).index(name)]
        limit = np.array([float(limits[name][k]) for k in ['boundN','boundP','boundT']])
        assert np.all(bound>0) and np.allclose(bound[:3]*bound[3],limit,rtol=1e-12,atol=1e-12)
        z = arc[name][keep]
        assert z.shape == (len(group),3) and np.isfinite(z).all()
        yes = (np.abs(z)/bound[:3] > bound[3]).any(axis=1)
        assert np.array_equal(yes,(np.abs(z)>limit).any(axis=1))
        if name in methods[:2]:
            b = arc['blocks_'+name][keep]
            assert b.shape == (len(group),30,3)
            assert np.abs(b.mean(axis=1)-z).max()<1e-10
            assert np.array_equal(yes,(np.abs(b.sum(axis=1))>30*limit).any(axis=1))
        alarm[name]=yes
    for scope,h in [('all',np.ones(len(group),bool)),('active',active)]:
        u,idx,n = np.unique(group[h],return_inverse=True,return_counts=True)
        w = 1/(len(u)*n[idx])
        assert abs(w.sum()-1)<1e-12
        for name in methods:
            old = metrics[clock,scope,name]
            assert int(old['windows'])==h.sum() and int(old['groups'])==len(u)
            assert abs(w@alarm[name][h]-float(old['bg']))<1e-12
        for comp in methods[1:]:
            x,y = alarm[main][h],alarm[comp][h]
            both,a,b,none = [int(((x==p)&(y==q)).sum()) for p,q in product([1,0],repeat=2)]
            assert both+a+b+none == len(x) and both+a == x.sum() and both+b == y.sum()
            diff = (x!=y)
            assert diff.sum()==a+b
            frac = np.mean([diff[idx==k].mean() for k in range(len(u))])
            assert abs(w@diff-frac)<1e-12
            rows.append(dict(clock=clock,scope=scope,control=comp,windows=len(x),segments=len(u),
                             both=both,A_only=a,B_only=b,neither=none,differ=a+b,
                             segments_differ=len(set(group[h][diff])),tp_min=-b,tp_max=a,
                             abs_err_rate_bound_pp=100*frac))
assert len(rows)==12
with (here/'disagreement.csv').open('w',newline='',encoding='utf8') as out:
    writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print('Checked all margins, split identities, two residual reconstructions and unit weights')
