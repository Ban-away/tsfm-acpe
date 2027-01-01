"""Recompute all reported paired intervals without the S48/S54 bootstrap helpers."""
import numpy as np,pandas as pd
from pathlib import Path
D=Path('reports/s63_codex')
R=Path('runs/s63_codex')
a=pd.read_csv(D/'effects.csv')
b=pd.read_csv(D/'interaction.csv')
g=dict(np.load(R/'paired.npz'))
assert len(pd.read_csv(D/'audit.csv'))==4 and len(pd.read_csv(D/'implementation.csv'))==8
assert not a.duplicated(['clock','condition','arm','control','channel']).any()
assert len(b)==40
rows=[]
for (tag,c),d in a.groupby(['clock','condition']):
    t=tag+'_'+c+'_'
    n=int(d.groups.iloc[0])
    assert n==(29 if tag=='other' and c=='active480' else 30)
    ix=np.random.default_rng(4601).integers(n,size=(5000,n))
    assert set(d.channel)=={'speed','pressure','temp','joint'}
    def col(name,ch):
        x=g[t+name]
        assert x.shape==(n,4) and np.max(np.abs((x[:,:3]/[20,5,1]).mean(1)-x[:,3]))<1e-12
        return x[:,['speed','pressure','temp','joint'].index(ch)]
    def check(x,y,r):
        delta=x-y
        lo,hi=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
        return max(abs(lo-r.lo),abs(hi-r.hi),abs(delta.mean()-r.delta))
    err=[]
    for r in d.itertuples():
        x=col(r.arm,r.channel); y=col(r.control,r.channel)
        err.extend([check(x,y,r),abs(x.mean()-r.candidate),abs(y.mean()-r.baseline),
                    abs(1-x.mean()/y.mean()-r.reduction)])
    dt=b[(b.clock==tag)&(b.condition==c)]
    for r in dt.itertuples():
        x=col('I',r.channel)-col('O',r.channel)
        y=col('randI'+r.seed,r.channel)-col('randO'+r.seed,r.channel)
        err.extend([check(x,y,r),abs(r.pretrained-x.mean()),abs(r.random-y.mean())])
    p=d[(d.arm=='I')&(d.control=='O')&(d.channel=='joint')].iloc[0]
    assert max(err)<1e-8
    rows.append([tag,c,len(d),len(dt),max(err),p.reduction>=.03 and p.hi<0])
out=pd.DataFrame(rows,columns='clock condition paired_checks interaction_checks max_error versus_external_pass'.split())
assert len(out)==4
out.to_csv(D/'verified.csv',index=False)
print(out.to_string(index=False))
