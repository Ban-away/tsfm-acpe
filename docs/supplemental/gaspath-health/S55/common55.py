"""Read-only S54 inputs. Per-model output cache contains only the missing calibration histories."""
from pathlib import Path
import sys, fcntl
import numpy as np
import pandas as pd
import common54 as s
from common54 import old, tags, pre, keys, linear, extra, controls, seeds, families, changed
D=Path("reports/s55_codex")
R=Path("runs/s55_codex")
protocol="3f6dca23be085921d609d707989107cd214ef45ba3efcfa0d04906c6ef43a9bf"
names=(pre,)+linear+extra+keys[1:]
ens=tuple(k+'_ensemble' for k in families)
means=tuple(k+'_mean' for k in families)
measures=('bg','N','P','T','rampN','rampP','rampT')
amp=old.amp
def lock(label):
    f=(R/(label+'.lock')).open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f
def write(name,rows,cols):
    d=pd.DataFrame(rows,columns=cols.split())
    assert len(d)>0 and d.notna().all().all() and np.isfinite(d.select_dtypes('number')).all().all()
    tmp=D/(name+'.tmp')
    d.to_csv(tmp,index=False,float_format='%.15g')
    tmp.replace(D/(name+'.csv'))
def csv(d,n):
    return pd.read_csv(d/(n+'.csv'),float_precision='round_trip')

def setup(deep=False):
    assert not sys.flags.optimize and old.sig(D/'protocol.md')==protocol
    s.frozen(deep)
    assert len(names)==16 and len(controls)==10 and len(set(names+ens+means))==22
    assert tuple(amp)==(20.,5.,1.) and tuple(changed)==(pre,'rand42','rand123','rand789')
    assert tuple(seeds)==(42,123,789)
    return old.sig(D/'protocol.md',s.R/'frozen.npz',s.R/'prepared.npz',s.s49.D/'group49.py',
                   s.s49.D/'common49.py',Path('reports/s21_codex/encode21.py'),
                   old.OD/'score46.py',old.OD/'common46.py',old.D/'learner47.py')
def calix(d):
    i=np.flatnonzero(d['p']==1)
    assert len(i)==7859 and len(np.unique(d['g'][i]))==17 and np.all(d['folds'][i]==4)
    return i
def check_partition():
    a,b=[dict() for _ in tags]
    for o,f in zip((a,b),('episodes','offset')):
        with np.load(old.O/(f+'.npz')) as h:
            for k in ('p','t','g','cut'):o[k]=h[k]
    with np.load('runs/s36_codex/bench.npz') as h:
        src=set(h['g'][h['p']==0])
    p=a['p'];g=a['g'];t=a['t'];f=p==0;c=p==1
    cal=set(g[c]);late=set(g[p>=2])|set(b['g'])
    assert b['p'].min()==2 and a['cut']==b['cut']
    assert (len(src),len(set(g[f])),int(f.sum()),len(cal),int(c.sum()),len(late))==(28,27,8719,17,7859,41)
    assert set(g[f])<=src and not src&(cal|late) and not cal&late
    assert t[f].max()+800<=t[c].min() and t[c].max()+800<=min(t[p>=2].min(),b['t'].min())
    gap=int(np.diff(np.sort(np.r_[t,b['t']])).min())-800
    assert gap==100
    with np.load(s.R/'prepared.npz') as h:assert h['tail'].shape==(8719,16,3)
    print("PARTITION OK",len(src),len(cal),len(late),gap,flush=True)
    return gap
def cache(m):return R/('cal_'+m+'.npz')
def readcache(m,i,src):
    with np.load(cache(m)) as f:
        assert str(f['key'])==m and str(f['source'])==src and np.array_equal(f['i'],i)
        chk=f['checks'];v=f['val']
        assert v.shape==(2,7859,30,3) and np.isfinite(v).all() and chk.shape==(4,) and chk.max()<.003
        return v,chk
def calnet(m,i,src):
    if m in changed:return readcache(m,i,src)[0]
    with np.load(old.R/(m+'.npz')) as f:
        y=f['original'][:,i]
    assert y.shape==(2,7859,30,3) and np.isfinite(y).all()
    return y

if __name__=='__main__':
    setup(True)
    check_partition()
    print('FROZEN S54 OK',flush=True)
