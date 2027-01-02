"""Stream aggregates from authorized read-only table. Never retain operating time keys outside private storage."""
import numpy as np
from pathlib import Path
import re,datetime as dt
R=Path("runs/intake02")
def acquire(query,table,cols):
    assert __debug__ and re.fullmatch(r'[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+',table)
    assert len(set(cols))==10 and all(re.fullmatch('[A-Za-z0-9_]+',k) for k in cols)
    a=np.load('runs/s46_codex/episodes.npz')
    fit=a['p']==0
    t=a['t'][fit]
    assert len(t)==8719 and (t%1800==1000).all() and np.diff(t).min()>=1800
    F,T,L,P,PC,N,TA,TB,H,V=cols
    f,z,l,p,pc,n,ta,tb,h,v=[c+'_mean' for c in cols]
    temp=f'(({ta}+{tb})*0.5)'
    avg=[f,z,l,p,pc+'*1000',f'{n}/sqrt(({temp}+273.15)/288.15)',temp,h,v,
         f'{T}_min-{F}_max-{L}_max',f'{T}_max-{F}_min-{L}_min']
    valid=['toUnixTimestamp64Milli(timestamp)%1000=0']+['isFinite('+expr+')' for expr in avg]
    valid+=[f'{c}_min<={c}_mean AND {c}_mean<={c}_max' for c in (F,T,L)]
    def wall(s):return dt.datetime.fromtimestamp(int(s),dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    key='(toInt64(toUnixTimestamp(timestamp))+28800)'
    full=R/'raw_blocks.npy'
    if not full.exists():
        parts=[]
        for j in range(0,len(t),1500):
            part=R/f'slice{j}.npy'
            ts=t[j:j+1500]
            if not part.exists():
                keys=','.join(map(str,map(int,ts)))
                sql=f"""SELECT intDiv({key},1800)*1800+1000 AS win,intDiv({key}%1800-1304,16) AS block,
                        count() AS n,uniqExact({key}) AS distinct_s,countIf({' AND '.join(valid)}) AS ok,
                        {','.join('avg('+i+')' for i in avg)}
                        FROM {table} WHERE timestamp>='{wall(ts[0]+312)}' AND timestamp<'{wall(ts[-1]+800)}'
                        AND {key}%1800>=1312 AND win IN ({keys})
                        GROUP BY win,block ORDER BY win,block"""
                data=np.asarray(query(sql),float)
                assert data.shape==(len(ts)*31,16),data.shape
                assert np.array_equal(data[:,0],ts.repeat(31)) and np.array_equal(data[:,1],np.tile(np.arange(31),len(ts)))
                assert np.all(data[:,2:5]==np.tile(np.r_[8,np.full(30,16)],len(ts))[:,None]),(j,(data[:,4]!=data[:,2]).sum())
                assert np.isfinite(data).all()
                np.save(part,data[:,5:].reshape(len(ts),31,11))
                print('blocks',j,len(ts),flush=True)
            parts.append(np.load(part))
        data=np.concatenate(parts)
        np.save(full,data)
        for j in range(0,len(t),1500):(R/f'slice{j}.npy').unlink()
    d=np.load(full)
    assert d.shape==(8719,31,11)
    x=a['x'][fit];c=a['c'][fit]
    truth=x[:,320:,:3].astype(float).reshape(len(t),30,16,3).mean(2)
    diff=d[:,1:,[3,5,4]]-d[:,:1,[3,5,4]]
    gaps=abs(truth-diff).max((0,1));cg=abs(c-d[:,0,[3,6,7]]).max(0)
    print('original data gaps',gaps,cg)
    assert max(max(gaps),max(cg))<.001
    assert np.all(d[:,:,9]<=d[:,:,1]-d[:,:,0]-d[:,:,2]+1e-9)
    assert np.all(d[:,:,10]>=d[:,:,1]-d[:,:,0]-d[:,:,2]-1e-9)
    if not (R/'ready.npz').exists():np.savez(R/'ready.npz',t=t,gaps=gaps,cg=cg)
