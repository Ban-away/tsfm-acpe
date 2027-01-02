"""Run inside the authorised environment, passing a read-only query function and operator mapping.
No pressure keys related to a fault, downstream responses, or detector results are used.
"""
import re
import datetime as dt
from pathlib import Path
import numpy as np
R=Path("runs/intake01")
def acquire(query,table,cols):
    assert __debug__ and not (R/'acquired.npz').exists()
    assert re.fullmatch(r'[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+',table)
    assert len(set(cols))==6 and all(re.fullmatch('[A-Za-z0-9_]+',k) for k in cols)
    F,T,L,P,N1,N2=cols
    a=np.load('runs/anchor01/starts.npz')
    tr=a['p']==0
    t,g=a['t'][tr],a['g'][tr]
    assert len(t)==8719 and len(np.unique(g))==27 and (t%1800==1000).all()
    def wall(s):return dt.datetime.fromtimestamp(int(s),dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    before,after=min(t)-86400,max(t)+800+86400
    assert after<=min(a['t'][a['p']==1])
    valid=[]
    for k in [F,T,L]:
        valid.append(f'isFinite({k}_min) AND isFinite({k}_mean) AND isFinite({k}_max) AND {k}_min<={k}_mean AND {k}_mean<={k}_max')
    low=' AND '.join(f'{k}_min>=-{cap} AND {k}_max<={cap} AND {k}_min<={k}_mean AND {k}_mean<={k}_max' for k,cap in [(P,10),(N1,100),(N2,100)])
    valid.append("toUnixTimestamp64Milli(timestamp)%1000=0")
    key='(toInt64(toUnixTimestamp(timestamp))+28800)'
    def select(width,where):
        offset=0 if width==300 else 1000
        tick=f'intDiv({key},{width})*{width}+{offset}'
        length=width-offset
        sql=f"""SELECT {tick} AS t,count() AS n,uniqExact({key}) AS distinct_s,
        countIf({' AND '.join(valid)}) AS ok,
        avg({T}_min-{F}_max-{L}_max) AS l,
        avg({T}_mean-{F}_mean-{L}_mean) AS m,
        avg({T}_max-{F}_min-{L}_min) AS u,
        avg({F}_mean) AS f0,avg({T}_mean) AS t0,avg({L}_mean) AS l0,
        avg({T}_min) - avg({F}_max) - avg({L}_max) AS lcheck,
        avg({T}_max) - avg({F}_min) - avg({L}_min) AS ucheck
        FROM {table} WHERE timestamp>='{wall(before)}' AND timestamp<'{wall(after)}'
        AND {where}
        GROUP BY t HAVING n={length} AND distinct_s={length} AND ok={length} ORDER BY t"""
        rows=query(sql)
        arr=np.array([[float(r[k]) for k in ('t','l','m','u','f0','t0','l0','lcheck','ucheck')] for r in rows],float).reshape(-1,9)
        assert np.isfinite(arr).all()
        assert np.allclose(arr[:,1],arr[:,7],rtol=0,atol=1e-9)
        assert np.allclose(arr[:,3],arr[:,8],rtol=0,atol=1e-9)
        assert np.allclose(arr[:,2],arr[:,5]-arr[:,4]-arr[:,6],rtol=0,atol=1e-9)
        assert (arr[:,1]<=arr[:,2]+1e-9).all() and (arr[:,2]<=arr[:,3]+1e-9).all()
        return arr[:,:7]
    # Admit only exact keys from the original fitting set.
    keys=','.join(map(str,map(int,t)))
    load=select(1800,f"{key}%1800>=1000 AND (intDiv({key},1800)*1800+1000) IN ({keys})")
    assert np.isin(load[:,0],t).all()
    quiet=select(300,low)
    eligible=np.zeros(len(quiet),bool)
    exclude=np.zeros(len(quiet),bool)
    for i in np.unique(g):
        start=min(t[g==i]);end=max(t[g==i])+800
        s=quiet[:,0]
        eligible |= ((s>=start-86400)&(s+300<=start))|((s>=end)&(s+300<=end+86400))
        exclude |= (s<end)&(s+300>start)
    quiet=quiet[eligible&~exclude]
    np.savez(R/'acquired.npz',load=load,quiet=quiet)
    print('load windows, candidate quiet intervals',len(load),len(quiet))
