"""S51. Frozen partitions, provenance and fit-only access."""
import fcntl
from pathlib import Path
from common50 import old,pre,tags,controls,keys,seeds,families,select,changed,inputs,baseline
import common50 as prev
import numpy as np
import pandas as pd

D=Path('reports/s51_codex')
R=Path('runs/s51_codex')
protocol='8773c6ab879c5947d839bdad6b2e9972976375b54e4f77ba33c7d720d80dc233'
def ready():
    prev.ready()
    assert old.sig(D/'protocol.md')==protocol
    assert all(prev.runfile(t,m).is_file() for t in tags for m in changed)
    assert not __import__('sys').flags.optimize

def lock(label):
    lk=(R/(label+'.lock')).open('a')
    fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lk

def save(path,**data):
    assert not path.exists()
    temp=path.with_suffix('.part.npz')
    np.savez(temp,**data)
    temp.replace(path)

def write(name,rows,cols):
    frame=pd.DataFrame(rows,columns=cols.split())
    assert len(frame)>0 and frame.notna().all().all()
    assert np.isfinite(frame.select_dtypes('number')).all().all()
    tmp=D/(name+'.tmp')
    frame.to_csv(tmp,index=False,float_format='%.13g')
    tmp.replace(D/(name+'.csv'))

def prep_sig():
    return old.sig(D/'protocol.md',D/'common51.py',D/'prepare51.py',old.OD/'fit46.py',
                   Path('reports/s45_codex/split45.py'),old.R/'foldindex.npz',old.D/'check47.py')
def fit_data():
    with np.load(R/'design.npz') as a:
        assert str(a['source'])==prep_sig()
        out=dict(a)
    assert len(out['fit'])==8719 and out['h'].shape==(8719,320,3)
    assert len(np.unique(out['g']))==27
    return out
def fold(k,a):
    with np.load(R/f'inputs{k}.npz') as z:
        assert str(z['source'])==prep_sig()
        tr=z['train'];te=z['test'];hist=z['history']
    assert np.array_equal(tr,np.flatnonzero(a['fold']!=k))
    assert np.array_equal(te,np.flatnonzero(a['fold']==k))
    assert not set(a['g'][tr])&set(a['g'][te])
    assert hist.shape==(len(tr),320,3) and np.isfinite(hist).all()
    return tr,te,hist
def gpu_sig():
    return old.sig(D/'forward51.py',prev.D/'time50.py',prev.D/'common50.py',
                   Path('reports/s21_codex/encode21.py'),D/'protocol.md',D/'common51.py')
def foldpath(k,key):return R/f'pair{k}_{key}.npz'
def read_fold(k,key,a):
    path=foldpath(k,key)
    with np.load(path) as p:
        assert str(p['source'])==gpu_sig() and str(p['key'])==key
        assert int(p['fold'])==k and str(p['data'])==old.sig(R/'design.npz',R/f'inputs{k}.npz')
        te=p['test']
        assert np.array_equal(te,np.flatnonzero(a['fold']==k))
        y=p['outputs']
        assert y.shape==(2,2,len(te),30,3) and np.isfinite(y).all()
        return te,y,p['checks']
def coef_sig(key):
    return old.sig(D/'fit51.py',D/'protocol.md',D/'common51.py',old.OD/'fit46.py',
                   *(foldpath(k,key) for k in range(4)))
def coefs(key):
    with np.load(R/('beta_'+key+'.npz')) as f:
        assert str(f['source'])==coef_sig(key) and str(f['key'])==key
        b=f['beta']
        assert b.shape==(2,3,30,48) and np.isfinite(b).all()
        return b,f['checks']
