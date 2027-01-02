"""Masked mechanical-state pass. No compressor discharge measurement is indexed."""
from pathlib import Path
import pandas as pd,numpy as np,sys,fcntl,hashlib,json
R=Path('runs/localmap01');D=Path('reports/localmap01')
M=Path('runs/s23_codex/monthly')
E=Path('runs/s46_codex/episodes.npz')
K=Path('runs/sec_v4/minmask.pkl')
COL=[0,2,4,5,7,8,9,10] # clock, power, IGV, ng, inlet T1 T2, inlet p, npt
assert __debug__ and 6 not in COL
def sig(*files):
    h=hashlib.sha256()
    for f in files:
        with f.open('rb') as s:
            for part in iter(lambda:s.read(1024*1024),b''):h.update(part)
    return h.hexdigest()
def stamp():
    return sig(D/'protocol.md',D/'scan.py',K)
def lock(label):
    fd=(R/(label+'.lock')).open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fd
def save(dst,**kw):
    assert not dst.exists()
    src=dst.with_suffix('.tmp.npz')
    np.savez(src,**kw);src.replace(dst)
def windows():
    ep=np.load(E)
    tr=ep['p']==0;g=ep['g'];ids=np.unique(g[tr]);fold=ep['folds']
    assert len(ids)==27 and not set(ids)&set(g[~tr]) and tr.sum()==8719
    m=pd.read_pickle(K)
    sel=m.usable&m.segment.isin(ids)
    assert m.index[sel].max()<m.index[m.segment.isin(g[~tr])].min()
    assert m.index[sel].is_unique and int(sel.sum())==288096
    time=ep['t']
    for i,u in enumerate(ids):
        rows=m.index[sel&(m.segment==u)].to_numpy(dtype='datetime64[s]').astype(int)
        assert (np.diff(rows)==60).all()
        t=time[g==u];k=np.unique(fold[g==u]);assert len(k)==1
        assert min(t)>=rows[0] and max(t)+800<=rows[-1]+60
        yield i,int(k[0]),int(rows[0]),int(rows[-1]+60)
def paths(lo,hi):
    m0,m1=np.array([lo,hi-1],dtype='datetime64[s]').astype('datetime64[M]').astype(int)
    for j in range(m0,m1+1):
        yield M/(str(np.datetime64(j,'M')).replace('-','')+'.npy')
def raw(lo,hi):
    chunks=[]
    for path in paths(lo,hi):
        a=np.load(path,mmap_mode='r')
        i,j=np.searchsorted(a[:,0],[lo,hi])
        chunks.append(a[i:j,COL])
    return np.concatenate(chunks)
def run(card):
    import torch
    torch.set_num_threads(1)
    hold=lock(str(card))
    assert torch.cuda.device_count()==1
    print(card,torch.cuda.get_device_name(),flush=True)
    source=stamp()
    for i,k,lo,hi in windows():
        if i%2!=card:continue
        dest=R/f'segment{i}.npz'
        if dest.exists():
            assert str(np.load(dest)['source'])==source
            continue
        v=raw(lo,hi)
        assert (np.diff(v[:,0])>=1).all() and (v[:,0]==np.floor(v[:,0])).all()
        # Access only times covered by the fitting segment.
        base=(lo+7)//8*8
        t=np.arange(base,hi-39,8,dtype='int64')
        first=np.searchsorted(v[:,0],t)
        valid=(first+39<len(v))
        valid[valid]=((v[first[valid],0]==t[valid])&(v[first[valid]+39,0]==t[valid]+39))
        vt=t[valid];pos=first[valid]
        events=[];quiet=[];count=np.array([len(t),len(vt),0,0,0,0])
        X=torch.as_tensor(v[:,1:],device='cuda',dtype=torch.float64)
        for a in range(0,len(pos),16384):
            ix=torch.as_tensor(pos[a:a+16384],device='cuda')
            times=torch.as_tensor(vt[a:a+16384],device='cuda')
            x=X[ix[:,None]+torch.arange(40,device='cuda')]
            keep=torch.isfinite(x).all(dim=(1,2)) & (x[:,:,[0,2,6]].amin(dim=1)>=torch.tensor([1200,10000,7000],device='cuda')).all(dim=1)
            count[2]+=int(keep.sum());x=x[keep];times=times[keep]
            T=x[:,:,3:5].mean(2)
            nc=x[:,:,2]/((T+273.15)/288.15).sqrt()
            # Each block stores power, vane, mechanical speed, corrected speed, intake temperature,
            # upstream pressure and power-turbine speed, in that order.
            B=torch.stack([x[:,:,0],x[:,:,1],x[:,:,2],nc,T,x[:,:,5],x[:,:,6]],2)
            B=B.reshape(len(x),5,8,7).mean(2)
            ok=(B[:,:,4].amax(1)-B[:,:,4].amin(1)<=1+1e-9)&(B[:,:,5].amax(1)-B[:,:,5].amin(1)<=.5+1e-9)
            count[3]+=int(ok.sum())
            B=B[ok];times=times[ok]
            P=B[:,:,0];delta=P[:,-1]-P[:,0]
            still=(times%40==0)&(P.amax(1)-P.amin(1)<=5+1e-9)
            count[4]+=int(still.sum())
            quiet.append((B[still,-1,2:4]-B[still,0,2:4]).cpu().numpy())
            proj=(P-P[:,:1])*delta.sign()[:,None]
            mask=(abs(delta)>=60-1e-9)&(abs(delta)<=600+1e-9)&((proj.cummax(1).values-proj).amax(1)<=25+1e-9)
            count[5]+=int(mask.sum())
            events.append((times[mask].cpu().numpy(),B[mask].cpu().numpy()))
        t0=np.concatenate([z[0] for z in events]);b=np.concatenate([z[1] for z in events]);q=np.concatenate(quiet)
        assert len(t0)==count[-1] and len(q)==count[-2]
        save(dest,t=t0,b=b,quiet=q,count=count,fold=k,source=source)
        print('segment',i,count.tolist(),flush=True)
        del X
if __name__=='__main__':run(int(sys.argv[1]))
