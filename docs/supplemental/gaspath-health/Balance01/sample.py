"""Aggregate only original fit clocks, using the authorized read-only connection."""
from pathlib import Path
import numpy as np
import datetime as dt
import re
R=Path("runs/balance01")
def acquire(query,table,columns):
    assert __debug__ and re.fullmatch(r'[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+',table)
    assert len(set(columns))==13 and all(re.fullmatch(r'[a-zA-Z0-9_]+',i) for i in columns)
    already=np.load('runs/s46_codex/episodes.npz')
    sel=already['p']==0
    starts=already['t'][sel]
    assert (starts%1800==1000).all() and len(starts)==8719 and np.diff(starts).min()>=1800
    if (R/'sample.npz').exists():raise FileExistsError
    supply1,supply2,front,rear,ret,p1,p2,ng,npt,vane,power,ta,tb=[i+'_mean' for i in columns]
    terms=[supply1,supply2,front,rear,ret,p1,p2,ng,npt,vane,power,ta,tb,f'pow({ng},2)',f'pow({npt},2)',f'{ng}/sqrt((({ta}+{tb})/2+273.15)/288.15)']
    # Future branch, supply, shaft and actuator values deliberately excluded.
    out=','.join([f'avg({col})' if col in [ret,power] else f'avg(if(bl<2,{col},0))' for col in terms])
    valid=' AND '.join(f'isFinite({c})' for c in terms)
    wall=lambda t:dt.datetime.fromtimestamp(int(t),dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    data=np.full((len(starts),32,len(terms)),np.nan)
    parts=[]
    for j in range(0,len(starts),1000):
        s=starts[j:j+1000]
        keys=','.join(map(str,map(int,s)))
        dst=R/f'part_{j}.npy'
        parts.append(dst)
        if not dst.exists() or np.any(np.load(dst)[:,2]>16):
            sql=f"""SELECT intDiv(toInt64(toUnixTimestamp(timestamp))+28800,1800)*1800+1000 AS origin,
            (toInt64(toUnixTimestamp(timestamp))+28800-origin) AS q0,
            if(q0<8,0,if(q0<320,1,2+intDiv(q0-320,16))) AS bl,
            count(),uniqExact(timestamp),countIf(toUnixTimestamp64Milli(timestamp)%1000=0 AND
            if(bl<2,({valid}),isFinite({ret}) AND isFinite({power}))),{out}
            FROM {table} WHERE timestamp>='{wall(s[0])}' AND timestamp<'{wall(s[-1]+800)}'
            AND origin IN ({keys}) AND ((q0>=0 AND q0<8) OR q0>=312)
            GROUP BY origin,bl ORDER BY origin,bl"""
            sql=sql.replace('(toInt64(toUnixTimestamp(timestamp))+28800-origin) AS q0,','').replace('q0','(toInt64(toUnixTimestamp(timestamp))+28800-origin)')
            if dst.exists():
                # An interrupted acquisition may have a malformed first time bin.
                old=np.load(dst)
                assert np.all(old[old[:,2]>16,1]==0)
                fixed=np.asarray(query(sql.replace(' AND origin IN',' AND bl=0 AND origin IN')),float)
                assert np.all(fixed[:,1]==0) and np.all(fixed[:,2]==8)
                rows=np.vstack([fixed,old[old[:,1]!=0]])
            else:rows=np.asarray(query(sql),float)
            assert rows.shape[1]==len(terms)+5
            np.save(dst,rows)
        rows=np.load(dst)
        idx=np.searchsorted(starts,rows[:,0])
        block=rows[:,1].astype(int)
        assert np.array_equal(starts[idx],rows[:,0]) and min(block)>=0 and max(block)==31
        assert len(set(zip(idx,block)))==len(idx)
        ok=(rows[:,2:5]==np.where(block[:,None]<2,8,16)).all(1) & np.isfinite(rows[:,5:]).all(1)
        data[idx[ok],block[ok]]=rows[ok,5:]
        print(j,len(rows),int(ok.sum()),flush=True)
    use=np.isfinite(data).all((1,2))
    assert use.mean()>=.95 and (already['active'][sel]&use).sum()>=100
    assert len(np.unique(already['g'][sel][already['active'][sel]&use]))>=12
    a=np.load('runs/anchor01/starts.npz')
    f=a['p']==0
    assert np.array_equal(a['t'][f],starts)
    w=data[use]
    known=already['c'][sel][use]
    gaps=[abs(w[:,1,10]-known[:,0]).max(),abs(w[:,1,11:13].mean(1)-known[:,1]).max(),
        abs(w[:,1,-1]-a['y0'][f][use,0]).max(),
        abs(w[:,2:,10]-w[:,1:2,10]-already['x'][sel][use,320:,0].reshape(len(w),30,16).astype(float).mean(2)).max(),
        abs(w[:,1,9]-np.load('runs/intake02/raw_blocks.npy')[use,0,8]).max()]
    print('usable',int(use.sum()),'align',gaps)
    assert max(gaps)<.001
    np.savez(R/'sample.npz',t=starts,use=use,h=data[:,:2],ret=data[:,2:,4],gaps=gaps)
    for part in parts:part.unlink()
