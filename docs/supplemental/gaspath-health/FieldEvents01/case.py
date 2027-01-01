"""Replay a document-defined event absent from the primary scoring grid.
Run in the private workspace with S54's import path. No coefficient updates.
The local anchor and alert list contain the private event times (site wall seconds).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import common54 as s
from split45 import apply as workpoint
from chronos.chronos2 import Chronos2Model
import json
torch.set_num_threads(2)
R=Path('runs/field_events01')
out=Path('reports/field_events01')
key='parallel_pre'
clock=np.load('runs/s46_codex/episodes.npz')
orig=np.load('runs/s55_codex/original.npz')
sealed=np.load('runs/s55_codex/sealed.npz')
limit=sealed['bounds'][list(sealed['method']).index(key),4:7]
power=np.load('runs/s45_codex/path.npz')
beta=np.load('runs/s54_codex/fit_parallel_pre.npz')['beta']
roster=np.load('runs/s36_codex/bench.npz')['g']
m=pd.read_pickle('runs/sec_v4/minmask.pkl')
minute=m.index.to_numpy(dtype='datetime64[m]').astype(int)
anchors=np.load(R/'anchor.npz');start,end=map(int,[anchors['start'],anchors['end']])
flag=np.load(R/'alerts.npz')['t']
def take(t):
    months=t.astype('datetime64[s]').astype('datetime64[M]').astype(str)
    arrays=[]
    for u,month in zip(t,months):
        a=np.load('runs/s23_codex/monthly/'+month.replace('-','')+'.npy',mmap_mode='r')
        j=np.searchsorted(a[:,0],u)
        b=np.array(a[j:j+800])
        if len(b)!=800 or not np.array_equal(b[:,0],np.arange(u,u+800)):
            arrays.append(np.full((800,19),np.nan))
        else:
            arrays.append(b)
    b=np.stack(arrays)
    ii=t[:,None]//60+np.arange(14);ix=np.searchsorted(minute,ii)
    g=m.segment.values[ix]
    valid=((minute[ix]==ii)&m.usable.values[ix]&(g==g[:,0,None])).all(1)
    ok=valid&np.isfinite(b).all((1,2))&(b[:,:,2]>=1200).all(1)&(b[:,:,5]>=10000).all(1)&(b[:,:,10]>=7000).all(1)
    a=b[ok]
    temp=a[:,:,7:9].mean(2)
    z=np.stack([a[:,:,2],a[:,:,5]/np.sqrt((temp+273.15)/288.15),a[:,:,6]*1000,a[:,:,-8:].mean(2)],2)
    c=np.stack([a[:,312:320,2].mean(1),temp[:,312:320].mean(1),a[:,312:320,9].mean(1)],1)
    x=(z-z[:,312:320].mean(1,keepdims=True)).astype('f')
    part=dict(c=c,x=x,g=g[ok,0])
    part['driver']=workpoint(part,slice(None),power['K'][4],power['B'][4]).astype('f')
    return part,ok
def forecast(x):
    # A single series per group. Input consists only of the history residual.
    x=torch.from_numpy(x).transpose(1,2).reshape(-1,320)
    def blocks(x,k):
        med=list(model.chronos_config.quantiles).index(.5)
        y=model(context=x,group_ids=torch.arange(len(x)),num_output_patches=k).quantile_preds[:,med]
        return y.repeat_interleave(30//k,dim=1).reshape(-1,3,30,16).mean(-1).transpose(1,2)
    return torch.stack([blocks(x,30),blocks(x.reshape(-1,64,5).mean(2),6)]).numpy()
@torch.inference_mode()
def residual(d):
    n=len(d['x'])
    actual=d['x'][:,320:,1:].astype(float).reshape(n,30,16,3).mean(2)
    d['x'][:,320:,1:]=0.
    a=s.eval_data(d,np.arange(n))
    assert not d['x'][:,320:,1:].any()
    nets=np.concatenate([forecast(h) for h in np.array_split(a['h'],(n+7)//8)],axis=1)
    pred=s.apply(a,nets,key,beta)
    return actual-d['driver'][:,320:].astype(float).reshape(n,30,16,3).mean(2)-pred
def summary(mask,r):
    if not mask.any():return dict(n=0)
    z=np.abs(r[mask]/limit).max(1)
    return dict(n=int(mask.sum()),alarms=int((z>1).sum()),median_score=float(np.median(z)),max_score=float(z.max()),signed_median=np.median(r[mask],axis=0).tolist())
assert not (out/'case.json').exists()
# Reconstruct uniform control sample to check wall time, input order and inference.
j=np.linspace(0,len(orig['i'])-1,11).astype(int)
i=orig['i'][j]
d,ok=take(clock['t'][i])
assert ok.all()
for k in ('x','driver','c','g'):
    assert np.allclose(d[k],clock[k][i],rtol=0,atol=1e-5),k
model=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True).cpu().eval().requires_grad_(False)
ref=orig['blocks_'+key][j]
test=residual(d)
assert np.allclose(ref.mean(1),orig[key][j])
gap=float((abs(test-ref)/limit).max())
print('block replay discrepancy',gap,flush=True)
assert gap<.001 and np.array_equal((abs(test.mean(1))>limit).any(1),(abs(ref.mean(1))>limit).any(1))
intervals=[('before',start-7200,start),('record',start,end),('after',end,end+7200)]
ranges={name:np.arange(((left+480+1799)//1800)*1800,right+1,1800)-800 for name,left,right in intervals}
t=np.concatenate(list(ranges.values()))
assert not np.isin(t,clock['t']).any()
d,good=take(t)
assert not np.isin(d['g'],roster).any()
t=t[good]
r=residual(d).mean(1)
seen=np.searchsorted(flag,t+800)-np.searchsorted(flag,t+320)
print("valid",len(t),'overlap',seen.tolist())
w={k:summary(np.isin(t,v),r) for k,v in ranges.items()}
w['concurrent']=summary(seen>0,r)
w.update(requested_by_period={k:len(v) for k,v in ranges.items()},replay_max=gap,n_requested=len(good),n_valid=len(t),in_roster=False)
print(w)
(out/'case.json').write_text(json.dumps(w,indent=2)+'\n')
