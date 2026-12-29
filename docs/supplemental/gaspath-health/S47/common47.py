from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,fcntl
from common46 import by,sig,weights,amp
D=Path('reports/s47_codex');R=Path('runs/s47_codex')
O=Path('runs/s46_codex'); OD=Path('reports/s46_codex')
seeds=[42,123,789]
def lock(label):
 f=(R/(label+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def save(key,**kw):
 tmp=R/(key+'.tmp.npz');np.savez(tmp,**kw);tmp.replace(R/(key+'.npz'))
def write(key,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert len(df) and df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),key
 tmp=D/(key+'.tmp');df.to_csv(tmp,index=False,float_format='%.10f');tmp.replace(D/(key+'.csv'))
def sample(tag):
 return dict(np.load(O/('episodes.npz' if tag=='original' else 'offset.npz')))
def assert_ready():
 assert (D/'sanity.csv').exists()
 assert sig(D/'protocol.md')==str(np.load(R/'foldindex.npz')['protocol'])
