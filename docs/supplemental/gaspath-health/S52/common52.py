"""Frozen sources and private caches. No raw data leave the workspace."""
import common51 as prior
import common50 as ref
import fcntl
from pathlib import Path
from common50 import old,pre,tags,controls,keys,seeds,families,select,changed,inputs,baseline

import numpy as np
import pandas as pd

D=Path('reports/s52_codex')
R=Path('runs/s52_codex')
protocol='639d785d36f6fd7e68925f2ec10b008841b4330982f88ed3adf83f892b28964b'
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


def source():
    return old.sig(D/'protocol.md',D/'common52.py',D/'prepare52.py',old.D/'check47.py',old.D/'learner47.py',
                   prior.D/'prepare51.py',prior.R/'design.npz',old.OD/'fit46.py',Path('runs/s45_codex/path.npz'),
                   *(old.R/f'fold{k}.npz' for k in range(4)))
def ready():
    assert not __import__('sys').flags.optimize
    prior.ready()
    assert old.sig(D/'protocol.md')==protocol
    assert str(np.load(R/'prepared.npz')['source'])==source()
    assert str(np.load(prior.R/'frozen.npz')['code'])==old.sig(*(prior.R/('beta_'+m+'.npz') for m in changed))
def dataset():
    a=prior.fit_data()
    with np.load(R/'prepared.npz') as f:a['target']=f['target']
    return a
def training(k,a):
    if k==4:return a['h'],a['target'],a['g']
    with np.load(old.R/f'fold{k}.npz') as p:
        tr=np.flatnonzero(a['fold']!=k)
        te=np.flatnonzero(a['fold']==k)
        assert np.array_equal(a['fit'][tr],p['train']) and np.array_equal(a['fit'][te],p['test'])
        assert not set(a['g'][tr])&set(a['g'][te])
        return p['history'],p['target'],a['g'][tr]
def code():
    return old.sig(D/'common52.py',D/'probe52.py',D/'protocol.md',R/'prepared.npz',
                   Path('reports/s21_codex/encode21.py'),Path('models/chronos-2/config.json'))
def weight_path(key):return R/f'fit_{key}.npz'
def out_path(key,tag):return R/f'{tag}_{key}.npz'
def frozen():
    ready()
    with np.load(R/'frozen.npz') as f:
        assert str(f['code'])==code()
        assert str(f['source'])==old.sig(*(weight_path(m) for m in changed))
def fit(key):
    with np.load(weight_path(key)) as f:
        assert str(f['code'])==code() and str(f['model'])==key
        assert f['beta'].shape==(3,30,48) and np.isfinite(f['beta']).all()
        return dict(f)
def output(key,tag,ix):
    with np.load(out_path(key,tag)) as f:
        assert str(f['code'])==code() and str(f['model'])==key and str(f['tag'])==tag
        assert np.array_equal(f['ix'],ix) and str(f['fit'])==old.sig(weight_path(key))
        a=f['outputs']
        assert a.shape==(2,len(ix),30,3) and np.isfinite(a).all()
        return a,f['checks']
