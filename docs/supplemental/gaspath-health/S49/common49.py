"""One cached evaluation of the native encoder with singleton group ids per model and clock."""
from pathlib import Path
import fcntl
import numpy as np
import pandas as pd
import common47 as old
import common48 as prev
from common48 import pre,tags,keys,controls,seeds,families,inputs,baseline
D=Path("reports/s49_codex")
R=Path("runs/s49_codex")
protocol="4d05cc82e50944675f99197389ed93ac75fb26709ef899d9a01c531bb1bc401b"
changed=keys[:4]
def ready():
    prev.ready()
    assert old.sig(D/"protocol.md")==protocol
    assert changed==(pre,"rand42","rand123","rand789")
def select(d,tag):
    late=prev.select(d,tag)
    ix=np.flatnonzero(d["p"]>=2)
    j=ix[d["p"][ix]==3]
    assert (len(j),len(set(d["g"][j])))==((189,8) if tag=="original" else (188,11))
    assert np.array_equal(late,ix[d["p"][ix]==2])
    assert not set(d["g"][ix])&set(d["g"][d["p"]<2])
    if tag=="original":assert np.all(d["folds"][ix]==4)
    return ix
def write(name,rows,columns):
    df=pd.DataFrame(rows,columns=columns.split())
    assert len(df) and df.notna().all().all() and np.isfinite(df.select_dtypes("number")).all().all(),name
    t=D/(name+".tmp")
    df.to_csv(t,index=False,float_format="%.13g")
    t.replace(D/(name+".csv"))
def code_sig():
    return old.sig(D/"common49.py",D/"group49.py",prev.D/"common48.py",D/"protocol.md")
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
