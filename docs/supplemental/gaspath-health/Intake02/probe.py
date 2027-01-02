"""One frozen Chronos pressure-channel probe. All readouts trained on outer training segments only."""
import numpy as np
import os,sys,fcntl,hashlib
from pathlib import Path
import common54 as s
import common51 as s51
from split45 import apply,estimate
from fit46 import solve
from transfer46 import predict
from encode21 import torch,net21
R=Path('runs/intake02')
D=Path('reports/intake02')
def data():
    s.frozen()
    a=s51.fit_data()
    original=np.load('runs/s46_codex/episodes.npz')
    tr=original['p']==0
    d={k:original[k][tr] for k in ('x','c','folds','g','t','active')}
    assert np.array_equal(d['t'],np.load(R/'ready.npz')['t'])
    assert np.array_equal(a['fit'],np.flatnonzero(tr))
    assert np.array_equal(d['folds'],a['fold']) and np.array_equal(a['g'],d['g'])
    assert np.diff(d['t']).min()>=1800 and sum(d['active'])==210 and len(set(d['g'][d['active']]))==21
    v=np.load(R/'raw_blocks.npy')
    q0=np.load('runs/s36_codex/bench.npz')
    fit=q0['p']==0
    q={k:q0[k][fit] for k in ('x','c','g')}
    q['y']=np.load('runs/s44_codex/basis.npz')['Y'][fit]
    q['t']=np.load('runs/s44_codex/bench.npz')['start'][fit]
    ids=np.unique(q['g'])
    assert len(ids)==28 and len(set(d['g']))==27
    assert np.array_equal(ids[np.searchsorted(ids,d['g'])],d['g'])
    q['f']=np.searchsorted(ids,q['g'])%4
    assert np.array_equal(np.searchsorted(ids,d['g'])%4,d['folds'])
    spans=[]
    for k in ids:
        ti=d['t'][d['g']==k];tj=q['t'][q['g']==k]
        spans.append([min(np.r_[ti,tj]),max(np.r_[ti+800,tj+416])])
    ss=np.array(sorted(spans))
    assert (ss[:-1,1]<=ss[1:,0]).all()
    return d,a,q,v
def origin(q,d,k):
    keep=np.flatnonzero(q['f']!=k)
    assert not set(q['g'][keep]) & set(d['g'][d['folds']==k])
    knots=np.quantile(q['c'][keep,0],[.2,.4,.6,.8])
    co=estimate(q,q['y'],keep,knots)
    path=np.load('runs/s45_codex/path.npz')
    assert np.max(abs(path['K'][k]-knots))<1e-8 and np.max(abs(path['B'][k]-co))<1e-8
    return knots,co
def base(d,knots,co):
    n=len(d['t'])
    driver=np.concatenate([apply(d,np.arange(i,min(n,i+256)),knots,co).astype(np.float32) for i in range(0,n,256)])
    return s.eval_data(dict(x=d['x'],driver=driver,c=d['c'],g=d['g']),np.arange(n))
def design(b,v):
    h,z=s.design(b,None,1,'tail')
    # Only pre-endpoint block averages. Outlet pressure never in extensions.
    delta=v[:,1:]-v[:,:1]
    return h,z,delta[:,:,[7,6,5,8,1]]
def arms(z,ext,net):
    for key in ['R','T']:
        left=z if key=='R' else np.concatenate([z,net],2)
        for kind,num in [('B',2),('C',4)]:
            cond=np.concatenate([left,ext[:,:,:num]],2)
            yield key+kind,cond
            yield key+kind+'plus',np.concatenate([cond,ext[:,:,-1:]],2)
def audit_future(d,params,b,v):
    # Change pressure response throughout the observation and all channels after each sampled cutoff.
    ids=np.arange(0,len(v),37)
    h0,z0,c0=design(b,v)
    gap=0.
    for j in (0,1,5,12,23,29):
        s0=320+16*(j+1)
        a={k:x[ids].copy() for k,x in d.items()}
        y=v[ids].copy()
        a['x'][:,320:,2]+=31
        a['x'][:,s0:,:]-=30
        y[:,1:,4]+=31
        y[:,j+2:]+=50
        f=base(a,*params)
        h,z,c=design(f,y)
        gap=max(gap,abs(h-h0[ids]).max(),abs(z[:,:j+1]-z0[ids,:j+1]).max(),
                abs(c[:,:j+1]-c0[ids,:j+1]).max(),abs(f['h']-b['h'][ids]).max())
    assert gap<1e-7,gap
    return gap
@torch.inference_mode()
def encode(model,H):
    results=[]
    for i in range(0,len(H),256):
        x=torch.as_tensor(H[i:i+256].copy(),device='cuda')
        out=[]
        for y,n in ((x,30),(x.reshape(len(x),64,5).mean(-1),6)):
            ids=torch.arange(len(y),device=x.device)
            pred=model(context=y,group_ids=ids,num_output_patches=n).quantile_preds[:,10]
            out.append(pred.repeat_interleave(30//n,dim=1).reshape(len(y),30,16).mean(-1))
        results.append(torch.stack(out,-1).cpu().numpy())
    return np.concatenate(results)
def signature():
    return s.old.sig(D/'protocol.md',D/'probe.py',D/'collect.py',R/'ready.npz',R/'raw_blocks.npy',s.R/'frozen.npz')
def run(card):
    lock=(R/f'lock{card}').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert __debug__ and torch.cuda.device_count()==1 and card in (0,1)
    print('device',card,torch.cuda.get_device_name(),flush=True)
    model=net21(0)
    assert len(model.encoder.block)==12 and list(model.chronos_config.quantiles).index(.5)==10
    assert not any(p.requires_grad for p in model.parameters())
    d,a,q,v=data()
    for k in (card,card+2):
        target=R/f'res{k}.npz'
        if target.exists():
            assert str(np.load(target)['source'])==signature()
            print('reuse',k,flush=True)
            continue
        te,old,checks=s51.read_fold(k,s.pre,a)
        tr=d['folds']!=k
        assert np.array_equal(np.flatnonzero(~tr),te)
        params=origin(q,d,k)
        b=base(d,*params)
        err=abs(b['h'][te]-a['h'][te]).max()
        assert err<1e-6,err
        future=audit_future(d,params,b,v)
        h,z,c=design(b,v)
        net=np.empty((len(tr),30,2))
        net[te]=old[0,:,:,:,1].transpose(1,2,0)
        sub=te[::37]
        gap=abs(net[sub]-encode(model,b['h'][sub,:,1])).max()
        assert gap<.003,gap
        # The original output on other training groups is cross-fitted using the held-out group.
        # Regenerate only those training rows under the current, isolated power map.
        net[tr]=encode(model,b['h'][tr,:,1])
        assert np.isfinite(net).all()
        print('fold',k,'n',tr.sum(),len(te),'future',future,'replay',gap,flush=True)
        out={}
        for key,cols in arms(z,c,net):
            pred,beta=solve(h,cols,b['y'][:,:,1],b['g'],tr,1.)
            r=b['y'][te,:,1]-pred[te]
            assert np.max(abs(pred[te]-predict(h[te],cols[te],beta)))<1e-7
            out[key]=r
            out['beta'+key]=beta
        assert len(out)==16
        meta=np.array([k,tr.sum(),len(te),err,future,gap])
        s.save(target,source=signature(),meta=meta,te=te,net=net,**out)
        print('sealed fold',k,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
