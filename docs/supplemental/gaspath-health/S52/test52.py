"""CPU-only algebra test. Deterministic fixtures, no plant data, no model inference."""
import numpy as np
import torch
from probe52 import Ridge,readout,LAMBDA

def check():
    # Nonuniform weights, variable location and scale, and a near-constant hidden dimension.
    n=11
    w=np.arange(1,n+1,dtype=float);w/=w.sum()
    target=np.arange(n*30*3,dtype=float).reshape(n,30,3)/51.
    target+=np.sin(target*1.2)
    decoded=[];operators=[];states=[];errors=[]
    for k in (30,6):
        d=30//k
        mu=np.arange(n*3).reshape(n,3)/37.
        scale=(np.arange(n*3).reshape(n,3)%5+1)/2.
        r=np.arange(n*3*k)[:,None]
        z=np.arange(768)[None,:]
        h=(np.sin(.17*r+.031*z)*np.cos(.1*r+.05*z)+.005*np.sin(.001*r*z))*.3
        h[:,0]=1.
        h[:,1]=1.+np.sin(r[:,0])*1e-9
        h=h.reshape(n,3,k,768)
        # Use the original CPU tensors in the same ingest and decode functions as on device.
        gram=Ridge.__new__(Ridge)
        gram.k=k;gram.d=d;gram.n=0;gram.frame=None
        gram.gram=torch.zeros(769,769+d,dtype=torch.float64)
        x=tuple(torch.from_numpy(u) for u in (h,mu[:,:,None,None],scale[:,:,None,None]))
        for sl in (slice(0,4),slice(4,9),slice(9,None)):
            gram.ingest(tuple(m[sl] for m in x),torch.from_numpy(target[sl]),torch.from_numpy(w[sl]))
        coeff,b,res=gram.solve()
        assert res<1e-7 and gram.n==n
        states.append(x);operators.extend([torch.from_numpy(coeff),torch.from_numpy(b)])
        # Independent explicit construction in physical time and weighted centering.
        A=[];Y=[];W=[]
        for i in range(n):
            for channel in range(3):
                for j in range(k):
                    A.append(h[i,channel,j])
                    Y.append([(target[i,j*d+u,channel]-mu[i,channel])/scale[i,channel] for u in range(d)])
                    W.append(w[i]/(3*k))
        A,Y,W=map(np.array,(A,Y,W))
        H=A-(W@A)[None,:]
        H/=np.maximum(np.sqrt(W@(H*H)),1e-6)
        Q=W@Y
        U=H.T*W
        beta=np.linalg.solve(U@H+LAMBDA*np.eye(768),U@(Y-Q))
        tst=H@beta+Q
        output=np.empty_like(target)
        row=0
        for i in range(n):
            for channel in range(3):
                for j in range(k):
                    for u in range(d):
                        output[i,j*d+u,channel]=mu[i,channel]+scale[i,channel]*tst[row,u]
                    row+=1
        decoded.append(output)
    got=readout(states,operators)
    for j in range(2):
        errors.append(np.max(np.abs(got[j]-decoded[j])))
    assert max(errors)<1e-7,errors
    print('PASS fine, coarse absolute errors',*[float(u) for u in errors])
if __name__=='__main__':check()
