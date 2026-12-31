"""Read-only audit of held-out residuals, coverage weighting and source times.
Run from the private project root in the engine environment, no imports from the fit.
"""
from pathlib import Path
import numpy as np
import json

r=Path('runs/g0h')
assert __debug__
with np.load('runs/s46_codex/episodes.npz') as a:
    fits=a['p']==0
    assert fits.sum()==8719
    t=a['t'][fits]
    assert len(np.unique(t))==len(t)
    assert np.diff(np.sort(t)).min()>=800
    g=a['g'][fits];fold=a['folds'][fits];active=a['active'][fits]
    y=a['x'][fits,320:,1:].astype(float).reshape(-1,30,16,3).mean(2)
    v=a['driver'][fits,320:].astype(float).reshape(-1,30,16,3).mean(2)
    assert len(np.unique(g[active]))==21
    assert [len(set(g[(fold==k)&active])) for k in range(4)]==[6,5,6,4]
    assert [len(set(g[fold==k])) for k in range(4)]==[7,7,6,7]
summary=json.loads((r/'report.json').read_text())
gap=0.
def same(x,b):
    global gap
    e=np.max(np.abs(np.asarray(x)-np.asarray(b)))
    gap=max(gap,e)
    assert e<1.e-8,e
for scope,keep,count in [('first96',np.ones(len(g),bool),6),('active480',active,30)]:
    ref=summary[scope]
    bank=[]
    groups,inv,n=np.unique(g[keep],return_inverse=True,return_counts=True)
    sample=np.random.default_rng(4601).integers(len(groups),size=(5000,len(groups)))
    def pooled(x):
        # flat sums per segment rather than first averaging time and then selecting windows
        w=n*count
        return np.bincount(np.repeat(inv,count),weights=x.reshape(-1))/w
    def compare(left,right,row):
        d=left-right
        same(np.mean(d),row['delta'])
        same(np.percentile(d[sample].sum(1)/len(groups),[2.5,97.5]),row['ci'])
    for pos in range(4):
        with np.load(r/f'pred{pos}.npz') as z:
            assert np.array_equal(z['g'],g) and np.array_equal(z['fold'],fold)
            m=str(z['model']); pred=z['prediction'][keep,:count]
            coverage=pooled(z['coverage'][keep,:count].astype(float))
        same(coverage.mean(),ref['coverage'])
        actual=y[keep,:count]
        baseline=v[keep,:count]
        block=[pooled(abs(actual[:,:,min(k,2)]-(pred[:,:,k]+baseline[:,:,min(k,2)]))) for k in range(5)]
        tr=ref['models'][m]['temperature']
        total=ref['models'][m]['joint']
        for key,k in [('original',2),('control',3),('added',4)]:
            same(block[k].mean(),tr[key])
            same(((block[0]/20+block[1]/5+block[k])/3).mean(),total[key])
        compare(block[4],block[3],tr['vs_control'])
        compare(block[4],block[2],tr['vs_original'])
        bank.append(block[4]-block[3])
        if pos:compare(bank[0],bank[pos],ref['interaction'][m])
    compare(bank[0],np.mean(bank[1:],axis=0),ref['interaction']['average'])
print('Both scopes, physical predictions, segment weights and confidence intervals verified',gap)
