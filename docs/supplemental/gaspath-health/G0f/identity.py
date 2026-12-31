"""Exact algebra for the fixed one-pole approximation. No operational measurements."""
from pathlib import Path
import sys
import json
import numpy as np
here=Path(__file__).resolve().parent
sys.path.append(str(here.parent/'G0e'))
from tangent import fixtures,scan,coefficient


def calculate():
    p=fixtures()
    n=len(p)
    ones=np.ones((n,30,1))
    scalar=scan(p,ones)
    r=scalar[:,:,0,0]
    v=scalar[:,:,0,1]
    w=scan(p**2,ones)[:,:,0,0]
    var=p**2+w-(p+r)**2
    assert var.min()>-1e-12
    a=np.exp(-1/6)
    # h is the variance of past power under a first-order smoother initialized at zero.
    h=np.zeros(n)
    y=np.zeros(n)
    check=0.
    for t in range(480):
        h=a*h+(1-a)/a*r[:,t]**2
        y=a*y+(h+r[:,t]**2-w[:,t])/12
        check=max(check,abs(h-var[:,t]).max(),abs(y-v[:,t]).max())
    # Deterministic independent histories, one 768-component message and gradient per block.
    k=np.arange(30)[None,:,None]
    j=np.arange(768)[None,None,:]
    b=np.arange(n)[:,None,None]
    E=np.sin(.0011*(j+3)*(k+1)+b*.4)/np.sqrt(768.)
    J=np.cos(.0013*(j+5)*(k+2)-b*.1)/np.sqrt(768.)
    for step in range(0,6,2):
        E[step+1]=E[step]
        J[step+1]=J[step]
    kernel=coefficient(p)
    # Benchmark: transmit full vectors and then evaluate at the destination.
    full=scan(p,E)[:,:,:,1].reshape(n,30,16,768).mean(2)
    inside=(J*full).sum(-1)
    # External projection onto destination gradients, followed by scalar filtering.
    source_to_dest=E@J.transpose(0,2,1)
    bank=scan(p,source_to_dest)[:,:,:,1].reshape(n,30,16,30).mean(2)
    shifted=np.diagonal(bank,axis1=1,axis2=2)
    original=scan(p,(E*J).sum(2,keepdims=True))[:,:,0,1].reshape(n,30,16).mean(2)
    observed=abs(inside-original).max()
    assert observed>1.e-9
    rank_check=0.
    # Identity independent of the particular coordinates of the Jacobian span.
    for i in range(n):
        Q,_=np.linalg.qr(J[i].T,mode='reduced')
        compressed=E[i]@Q
        C=scan(p[i:i+1],compressed[None])[:,:,:,1].reshape(30,16,30).mean(1)
        rank_check=max(rank_check,abs((C*(J[i]@Q)).sum(1)-inside[i]).max())
    # No need to evaluate messages or projections using future measurements.
    residuals=dict(dispersion=float(check),bank=float(abs(shifted-inside).max()),
                   span=float(rank_check),matrix=float(abs(inside-(kernel*source_to_dest.transpose(0,2,1)).sum(2)).max()))
    assert max(residuals.values())<1.e-10
    return dict(errors=residuals,source_only_differs=bool(observed>1.e-9),
                current_block_decay=float(a**16))


if __name__=='__main__':
    assert __debug__
    print(json.dumps(calculate(),indent=2))
