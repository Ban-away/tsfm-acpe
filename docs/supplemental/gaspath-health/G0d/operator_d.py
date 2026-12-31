"""Finite memory of signed load increments. All horizon indices start after the history."""
import torch
import numpy as np


def drive(power):
    assert power.ndim==2 and power.shape[1]==800
    x=(power[:,320:]-power[:,316:796])/240.
    return x.clamp_min(0),(-x).clamp_min(0)


def kernels(power):
    # Propagate coefficients of 30 independent messages. No future message can contribute.
    u,d=drive(power)
    n=len(u)
    a=float(np.exp(-1/6))
    U=power.new_zeros(n,30)
    D=U.clone()
    C=U.clone()
    states=power.new_zeros(n,30,3,30)
    for t in range(480):
        j=t//16
        up=u[:,t:t+1]
        down=d[:,t:t+1]
        C.mul_(a).addcmul_(down,U).addcmul_(up,D,value=-1.)
        U.mul_(a)
        D.mul_(a)
        U[:,j]+=up[:,0]
        D[:,j]+=down[:,0]
        states[:,j,0]+=U
        states[:,j,1]+=D
        states[:,j,2]+=C
    states/=16.
    linear=states[:,:,1]-states[:,:,0]
    cross=states[:,:,2]
    totals=torch.stack([u.reshape(n,30,16).sum(2),d.reshape(n,30,16).sum(2)],2)
    scalar=torch.cat((states.sum(-1),totals),dim=2)
    return linear,cross,scalar


def explicit(p,v):
    # Direct vector recurrence for the independent verification, no basis matrices.
    a=np.exp(-1/6)
    U=np.zeros_like(v[:,0])
    D=np.zeros_like(U)
    C=np.zeros_like(U)
    V=np.zeros_like(v)
    for t in range(320,800):
        j=(t-320)//16
        dx=(p[:,t:t+1]-p[:,t-4:t-3])/240.
        up=np.maximum(0,dx)
        down=np.maximum(0,-dx)
        C=a*C+down*U-up*D
        U=a*U+up*v[:,j]
        D=a*D+down*v[:,j]
        V[:,j]+=(D-U+C)/16.
    return V


def checks(p):
    assert p.dtype==torch.float64
    x=p[::521].clone()
    sample=torch.zeros(4,800,dtype=x.dtype,device=x.device)
    sample[1,320:]=60.
    sample[2,320:328]=60.
    sample[3]=-sample[2]
    l,c,s=kernels(sample)
    assert not l[0].any() and not c[:2].any() and c[2,0,0]>0 and c[2,0,0]==-c[3,0,0]
    lin,cross,sc=kernels(x)
    assert not lin.triu(1).any() and not cross.triu(1).any()
    values=np.random.default_rng(4601).normal(size=(len(x),30,13))
    ref=explicit(x.cpu().numpy(),values)
    err=np.max(abs(ref-(lin+cross).cpu().numpy()@values))
    # All endpoints, one independent perturbation per history and horizon.
    r=x[:,None,:].expand(-1,30,-1).clone()
    mask=torch.arange(800,device=x.device)[None,:]>=320+torch.arange(1,31,device=x.device)[:,None]*16
    r+=mask[None]*1.e4
    tests=kernels(r.flatten(0,1))
    causal=0.
    for alt,base in zip(tests,(lin,cross,sc)):
        dif=(alt.reshape(len(x),30,30,-1)-base[:,None]).abs().amax(-1)
        causal=max(causal,float(dif.tril().max()))
    assert max(causal,err)<1.e-8
    return dict(recursion=err,after_block=causal,turn=float(c[2,0,0]))


if __name__=='__main__':
    p=torch.as_tensor(np.random.default_rng(4601).normal(size=(521,800)))
    print(checks(p))
