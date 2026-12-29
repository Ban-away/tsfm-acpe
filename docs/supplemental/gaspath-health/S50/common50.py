"""Shared immutable inputs for S50. Only the fitting side constructs a time operator."""
from pathlib import Path
import fcntl
import numpy as np
import pandas as pd
import common49 as prev
from common49 import old,pre,tags,controls,keys,seeds,families,inputs,select,changed,baseline

D=Path("reports/s50_codex")
R=Path("runs/s50_codex")
protocol="ab1d681774b7e12f9453d66a4b04af94f04aa9e2d9a8dcb5bfc13c0ddfdfa28b"
def ready():
    prev.ready()
    assert old.sig(D/"protocol.md")==protocol
    assert all(prev.runfile(t,key).is_file() for key in changed for t in tags)
def check_partition(a,b):
    p=a["p"]
    fit=np.flatnonzero(p==0)
    cal=np.flatnonzero(p==1)
    late=np.flatnonzero(p>=2)
    assert len(fit)==8719 and len(set(a["g"][fit]))==27
    assert len(cal)==7859 and len(set(a["g"][cal]))==17
    with np.load(old.R/"foldindex.npz") as m:assert np.array_equal(fit,m["train"])
    assert np.all(a["folds"][fit]<4) and np.all(a["folds"][p>0]==4)
    assert np.all(b["p"]>=2)
    part=[set(a["g"][fit]),set(a["g"][cal]),set(a["g"][late])|set(b["g"])]
    assert sum(map(len,part))==len(set.union(*part))
    assert a["t"][fit].max()+800<=a["t"][cal].min()
    assert a["t"][cal].max()+800<=min(a["t"][late].min(),b["t"].min())
    assert np.diff(np.sort(np.r_[a["t"],b["t"]])).min()>=800
    assert set(a["g"][p==2])==set(b["g"][b["p"]==2])
    sanity=pd.read_csv(old.D/"sanity.csv")
    assert len(sanity)==5 and not sanity.intersection.any() and sanity.map_error.max()<1e-8
    assert sanity.path_error.max()<.001 and sanity.future_error.max()<1e-7
    return fit
def code_sig():
    return old.sig(D/"common50.py",D/"time50.py",D/"protocol.md",prev.D/"common49.py",prev.D/"group49.py")
def bank_path(key):return R/("fit_"+key+".npz")
def check_bank(key,fit,g):
    with np.load(bank_path(key)) as a:
        assert str(a["source"])==code_sig() and str(a["model"])==key
        assert np.array_equal(a["fit"],fit) and np.array_equal(a["groups"],g)
        for name,n in (("fine",51),("coarse",11)):
            x=a[name]
            assert x.shape[:2]==(12,3) and x.shape[-2:]==(n,n)
            assert np.isfinite(x).all() and x.min()>=0 and abs(x.sum(-1)-1).max()<1e-5
        return a["fine"],a["coarse"],a["checks"]
def get(tag,key,i):
    with np.load(runfile(tag,key)) as f:
        assert str(f["source"])==code_sig() and np.array_equal(f["i"],i)
        assert str(f["bank"])==old.sig(bank_path(key)) and str(f["model"])==key
        return f["val"],f["checks"]
def save(tag,key,i,out,checks):
    path=runfile(tag,key)
    tmp=path.with_suffix(".tmp.npz")
    assert not path.exists() and np.isfinite(out).all() and out.shape==(2,len(i),30,3)
    np.savez(tmp,source=code_sig(),bank=old.sig(bank_path(key)),model=key,i=i,val=out,checks=checks)
    tmp.replace(path)
def runfile(tag,key):return R/(tag+"_"+key+".npz")
def write(name,rows,columns):
    df=pd.DataFrame(rows,columns=columns.split())
    assert len(df) and df.notna().all().all() and np.isfinite(df.select_dtypes("number")).all().all(),name
    t=D/(name+".tmp")
    df.to_csv(t,index=False,float_format="%.13g")
    t.replace(D/(name+".csv"))
def worker_lock(card):
    lock=(R/("worker%d.lock"%card)).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock
