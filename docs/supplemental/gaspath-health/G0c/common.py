"""Inputs are strictly causal at the 16-second block endpoint."""
from pathlib import Path
import numpy as np
from physics import lag,remove,fit_only,out,safe_save


def archive():
    x,g,f,active=fit_only()
    with np.load('runs/s46_codex/episodes.npz') as src:
        c=src['c'][src['p']==0].astype(float)
    assert c.shape==(len(x),3)
    return x,g,f,active,c


def blocks(v):
    return v.reshape(len(v),-1,16).mean(2)


def historian(x):
    # Power and exhaust histories only, all operations are window-local.
    assert x.shape[1:]==(320,4)
    p=x[:,:,0]
    q=remove(p,x[:,:,3:4])[:,:,0]
    B=blocks(p)
    h=blocks(lag(p,6))
    L=remove(B,np.stack([h,np.roll(h,10,axis=1)],2))
    norm=np.linalg.norm(L,axis=1,keepdims=True)
    z=L/np.where(norm>1e-8,norm,np.inf)
    return q,z


def design(x,c):
    p=x[:,:,0]
    def shifts(v):
        return blocks(v[:,320:]-v[:,312:320].mean(1,keepdims=True))
    x0=np.stack([shifts(p),shifts(lag(p,1)),shifts(lag(p,6))],2)
    ctx=np.column_stack([np.ones(len(c)),(c-[5000,20,100])/[1000,10,5]])
    return (x0[:,:,:,None]*ctx[:,None,None,:]).reshape(len(x),30,12)


def validate(x,c):
    i=np.arange(0,len(x),37)
    b=x[i].copy()
    q,z=historian(b[:,:320])
    a=design(b,c[i])
    b[:,:,3]+=3.0+.01*b[:,:,0]
    qb,zb=historian(b[:,:320])
    aff=abs(q-qb).max()
    assert np.array_equal(z,zb)
    b[:,320:,1:]=1e5
    yerr=abs(a-design(b,c[i])).max()
    perr=0.
    for k in range(1,31):
        mod=b.copy()
        mod[:,320+16*k:,0]+=7.e3
        perr=max(perr,abs(design(mod,c[i])[:,:k]-a[:,:k]).max())
    zz=np.einsum('nij,nij->nj',z,z)
    p=blocks(b[:,:320,0])
    proj=max(np.abs(z.sum(1)).max(),abs(np.einsum('nij,ni->nj',z,p)).max(),
             abs(zz-(zz>.5)).max())
    assert np.isfinite(z).all() and max(aff,yerr,perr,proj)<1.e-8
    flat=b[:5,:320].copy()
    flat[:,:,0]=0
    assert not historian(flat)[1].any()
    return dict(shift_error=aff,target_error=yerr,power_error=perr,orthogonality=proj)
