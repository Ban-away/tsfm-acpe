"""Outcome-blind matching. Only the legacy quality flags use the two speed floors."""
from pathlib import Path
import os,sys,hashlib,json,fcntl
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter1d

root=Path('runs/g0d')
paths=sorted(Path('runs/s23_codex/monthly').glob('??????.npy'))
episodes=Path('runs/s46_codex/episodes.npz')
types=['direction','rate','turn']


def checksum(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for z in iter(lambda:f.read(1<<20),b''):h.update(z)
    return h.hexdigest()


def save(name,data):
    s=json.dumps(data,allow_nan=False,indent=2,default=lambda n:n.item())
    with (root/(name+'.json')).open('x') as f:f.write(s+'\n')


def months(lo,hi):
    assert len(paths)==53 and (paths[0].parent.parent/'seconds.ok').exists()
    for j,p in enumerate(paths):
        z=np.load(p,mmap_mode='r')
        if z[0,0]>hi:break
        if z[-1,0]<lo:continue
        begin=z[0,0]
        if j:z=np.vstack([np.load(paths[j-1],mmap_mode='r')[-103:],z])
        assert z.shape[1]==19 and (np.diff(z[:,0])>0).all()
        yield z,begin


def scan():
    with np.load(episodes) as f:
        p,g=f['p'],f['g']
        G=np.unique(g[p==0])
        assert len(G)==27 and not set(G)&set(g[p!=0]) and (p==0).sum()==8719
    m=pd.read_pickle('runs/sec_v4/minmask.pkl')
    minute=m.index.to_numpy(dtype='datetime64[m]').astype(int)
    groups=m.segment.values
    ok=m.usable.values&np.isin(groups,G)
    assert minute[ok].max()<minute[np.isin(groups,g[p!=0])].min()
    tables=[]
    total=0
    for z,begin in months(minute[ok].min()*60,minute[ok].max()*60+59):
        t=z[:,0].astype(np.int64)
        k=np.searchsorted(minute,t//60)
        assert np.array_equal(minute[k],t//60)
        seg=groups[k]
        valid=ok[k]&np.isfinite(z).all(1)&(z[:,2]>=1200)&(z[:,5]>=10000)&(z[:,10]>=7000)
        reset=np.maximum.accumulate(np.where(np.r_[True,(np.diff(t)!=1)|(seg[:-1]!=seg[1:])|~valid[:-1]|~valid[1:]],np.arange(len(t)),0))
        i=np.flatnonzero(valid&(t>=begin)&(t%8==7)&(np.arange(len(t))-reset>=103))
        total+=len(i)
        for offset in range(0,len(i),20000):
            j=i[offset:offset+20000]
            idx=j[:,None]+np.arange(-103,1)
            P=z[idx,2].reshape(-1,13,8).mean(2)
            d=P[:,[6,12]]-P[:,[0,6]]
            net=P[:,-1]-P[:,0]
            u=(P-P[:,:1])*np.sign(net[:,None])
            straight=(abs(net)>=60)&(abs(net)<=600)&((np.maximum.accumulate(u,axis=1)-u).max(1)<=25)
            turn=(d.prod(1)<0)&(abs(d).min(1)>=60)&(abs(d).max(1)<=600)
            turn&=((P-P[:,6:7])*np.sign(d[:,:1])).max(1)<=25
            mono=(np.ptp(P[:,:7],axis=1)<=25)&(abs(d[:,1])>=60)&(abs(d[:,1])<=600)
            take=straight|turn|mono
            if not take.any():continue
            I=idx[take]
            temp=(z[I,7]+z[I,8])*.5
            temp=temp.reshape(-1,13,8).mean(2)
            bar=z[I,9].reshape(-1,13,8).mean(2)
            E=(np.ptp(temp,axis=1)<=1)&(np.ptp(bar,axis=1)<=.5)
            cmd=z[I,1].reshape(-1,13,8).mean(2)
            gap=abs(z[I[:,:8],1]-z[I[:,:8],2]).mean(1)
            rate=abs(np.diff(P[take],axis=1))
            a=np.stack([t[j[take]],seg[j[take]],straight[take],turn[take],mono[take],E,
                        P[take,0],P[take,6],P[take,12],temp[:,-1],bar[:,-1],gap,
                        cmd[:,0],cmd[:,6],cmd[:,-1],rate.max(1)/8,rate[:,6:].max(1)/8],1)
            tables.append(a)
    h=pd.DataFrame(np.concatenate(tables),columns='t g straight turn mono env start mid end temp bar gap c0 cm c1 peak last'.split())
    assert (np.diff(h.t)>0).all()
    return h,total


def pool(data,name):
    if name=='turn':
        h=data[(data.env==1)&((data.turn==1)|(data.mono==1))].copy()
        h['dp']=h.end-h.mid
        h['left']=h.turn==1
        h['speed']=h['last']
        h['credible']=(h.gap<=100)&((h.c1-h.cm)*np.sign(h.dp)>=60)&(~h.left|((h.cm-h.c0)*np.sign(h.mid-h.start)>=60))
        val=np.where(h.left,np.minimum(abs(h.mid-h.start),abs(h.dp)),abs(h.dp))
    else:
        h=data[(data.env==1)&(data.straight==1)].copy()
        h['dp']=h.end-h.start
        h['left']=h.dp>0 if name=='direction' else h.peak*8>=abs(h.dp)/3
        h['speed']=h.peak
        h['credible']=(h.gap<=100)&((h.c1-h.c0)*np.sign(h.dp)>=60)
        val=abs(h.dp)
    h['amp']=abs(h.dp)
    h['rank']=val
    ids=[]
    for _,v in h.groupby('g'):
        times=v.t.values
        free=np.ones(len(v),bool)
        for j in np.lexsort((times,-v['rank'].values)):
            if free[j]:
                ids.append(v.index[j])
                free[np.searchsorted(times,times[j]-159):np.searchsorted(times,times[j]+160)]=False
    h=h.loc[sorted(ids)].copy()
    assert (np.diff(h.t)>=160).all()
    return h


def pairs(h,name):
    cols=['end','temp','bar','t']
    tol=np.array([25.,.5,.3,86400.])
    result=[[],[]]
    for _,v in h.groupby('g'):
        l=v[v.left];r=v[~v.left]
        if not len(l) or not len(r):continue
        X=l[cols].values;Y=r[cols].values
        near=cKDTree(X/tol).sparse_distance_matrix(cKDTree(Y/tol),1+1e-9,p=np.inf,output_type='coo_matrix')
        i,j=near.row,near.col
        if not len(i):continue
        a,b=l.iloc[i],r.iloc[j]
        z=abs(X[i]-Y[j])/tol
        ratio=abs(np.log(a.amp.values/b.amp.values))/np.log(1.25)
        allowed=(z<=1).all(1)&(ratio<=1)
        if name!='direction':
            allowed&=a.dp.values*b.dp.values>0
            if name=='rate':
                allowed&=(abs(a.start.values-b.start.values)<=25)&(a.speed.values>=1.5*b.speed.values)
            else:allowed&=abs(a.mid.values-b.mid.values)<=25
        for k in (0,1):
            keep=allowed.copy()
            if k:keep&=a.credible.values&b.credible.values&(abs(a.c1.values-b.c1.values)<=100)
            if not keep.any():continue
            m=np.full((len(l),len(r)),10.*(min(len(l),len(r))+1))
            m[i[keep],j[keep]]=np.sum(z[keep]**2,1)+ratio[keep]**2
            u,w=linear_sum_assignment(m)
            sel=m[u,w]<6
            result[k].extend(zip(l.index[u[sel]],r.index[w[sel]]))
    return [np.asarray(v,dtype=int).reshape(-1,2) for v in result]


def freeze():
    assert __debug__ and root.resolve()==Path.cwd()/root
    lock=(root/'match.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (root/'matches.npz').exists()
    data,total=scan()
    receipt={'clock_candidates':total,'counts':{}}
    m={}
    for name in types:
        h=pool(data,name)
        c={'left':h.left.sum(),'right':(~h.left).sum(),'command_ok':h.credible.sum()}
        for label,ix in zip(['geometry','command'],pairs(h,name)):
            tag=name+'_'+label
            a=h.loc[ix[:,0]];b=h.loc[ix[:,1]]
            assert np.unique(ix).size==ix.size and (a.g.values==b.g.values).all()
            ids=np.r_[a.t,b.t].astype('int64')
            assert np.all(np.diff(np.sort(ids))>=160)
            ng=a.g.value_counts()
            c[label]={'pairs':len(ix),'groups':len(ng),'largest':int(ng.max()) if len(ng) else 0}
            sign=np.ones(len(a)) if name=='direction' else np.sign(a.dp.values)
            m[tag]=np.column_stack([a.t,b.t,a.g,sign]).astype('int64')
        receipt['counts'][name]=c
    f=Path(os.environ['GASPATH_SCRATCH'])/'matches.npz'
    np.savez(f,**m)
    os.link(f,root/f.name)
    with (root/'sealed').open('x') as out:out.write(checksum(root/f.name))
    save('support',receipt)
    print(receipt)


if __name__=='__main__':freeze()
