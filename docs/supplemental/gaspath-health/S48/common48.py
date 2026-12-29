"""S48 only consumes frozen S46/S47 data. All dense outputs stay in the private runs directory."""
from pathlib import Path
import numpy as np
import pandas as pd
import common47 as old
import fcntl
D=Path("reports/s48_codex")
R=Path("runs/s48_codex")
tags=("original","other")
families=("rand","tcn","gru")
seeds=(42,123,789)
pre="parallel_pre"
invariant=("common","last","tail")
controls=("common","history","last","tail")+tuple(f+"_"+m for f in families for m in ("mean","ensemble"))
keys=(pre,)+tuple(f+str(s) for f in families for s in seeds)
protocol="2112c889a41509710b013694790af905f5c03147acc28de437c2c13d16e7bdaa"
def ready():
    old.assert_ready()
    assert old.sig(D/"protocol.md")==protocol
    assert list(seeds)==old.seeds and np.array_equal(old.amp,[20.,5.,1.])
def write(name,rows,columns):
    df=pd.DataFrame(rows,columns=columns.split())
    assert len(df) and df.notna().all().all() and np.isfinite(df.select_dtypes("number")).all().all(),name
    t=D/(name+".tmp")
    df.to_csv(t,index=False,float_format="%.13g")
    t.replace(D/(name+".csv"))
def flip(h):
    return np.concatenate((h[:,80:160],h[:,:80],h[:,160:]),1)
def inputs(d,idx):
    return d["x"][idx,:320,1:]-d["driver"][idx,:320]
def select(d,tag):
    i=np.flatnonzero(d["p"]==2)
    a=d["active"][i]
    assert (len(i),len(set(d["g"][i])),sum(a),len(set(d["g"][i[a]])))==(
        (17708,30,533,30) if tag=="original" else (17652,30,504,29))
    assert np.array_equal(a,np.ptp(d["x"][i,312:,0].astype(float),axis=1)>d["cut"])
    return i
def baseline(tag,name,i):
    if name in (pre,"rand42"):
        p=("net" if tag=="original" else "shift")+str(int(name!=pre))+".npz"
        with np.load(old.O/p) as f:
            return f["val"][:,0][:,i]
    with np.load(old.R/(name+".npz")) as f:
        return f[tag][:,i]
def code_sig():
    return old.sig(D/"common48.py",D/"order48.py",D/"protocol.md")
def runfile(tag,key):
    return R/(tag+"_"+key+".npz")
def save(tag,key,i,out,checks):
    path=runfile(tag,key)
    tmp=path.with_suffix(".tmp.npz")
    assert not path.exists() and np.isfinite(out).all() and out.shape==(2,len(i),30,3)
    np.savez(tmp,source=code_sig(),i=i,val=out,checks=checks)
    tmp.replace(path)
def get(tag,key,i):
    with np.load(runfile(tag,key)) as f:
        assert str(f["source"])==code_sig() and np.array_equal(f["i"],i)
        return f["val"],f["checks"]
def worker_lock(card):
    lock=(R/("worker%d.lock"%card)).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock
