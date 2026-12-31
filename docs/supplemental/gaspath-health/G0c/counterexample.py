"""Dimensionless closed-loop counterexamples. No station parameters or field records."""
import json
import numpy as np
from physics import lag, remove


def system(request, efficiency=1., fuel_quality=1.):
    # Linearized normalized feedback illustration. No limiter or map inversion.
    n=p=theta=integral=0.
    out=[]
    for cmd in request:
        e=cmd-p
        u=.7*e+integral
        integral+=.1*e
        drive=efficiency*fuel_quality*u
        n+=.35*(drive-n)
        p+=.45*(n-p)
        pc=.8*n+.2*drive
        theta+=(1-np.exp(-1/6))*(.7*drive+.3*n-theta)
        out.append([p,n,pc,theta,u])
    return np.array(out)


def main():
    ref=np.r_[np.zeros(80),np.ones(320),np.full(320,.5)]
    a=system(ref)
    b=system(ref,efficiency=.9)
    c=system(ref,fuel_quality=.9)
    err=np.abs(c-b).max()
    assert err<1e-9
    assert abs(b[-1,-1]/a[-1,-1]-1/.9)<1e-9 and abs(a[-1,:4]-b[-1,:4]).max()<1e-9
    d=dict(equivalent_error=err,steady_command_increase=b[-1,-1]/a[-1,-1]-1.,
           max_observed_transient=np.max(abs(a[:,:4]-b[:,:4])),
           steady_observation_change=abs(a[-1,:4]-b[-1,:4]).max())
    for key,power in [('settled',np.ones(480)),('step',ref[0:480]),('ramp',np.linspace(0.,1.,480))]:
        P=power[None,:]
        Z=lag(P,6.)[...,None]
        yy=remove(P,Z)
        gain_error=abs(remove(P,Z+2.+3.*P[...,None])-yy).max()
        rank=np.linalg.matrix_rank(np.column_stack([np.ones(P.size),P.ravel(),Z.ravel()]),tol=1e-9)
        assert gain_error<1e-9 and rank=={'settled':1,'step':3,'ramp':3}[key]
        d[key]=dict(rank=int(rank),affine_error=gain_error,
                    lag_fraction=float(np.linalg.norm(yy)/np.linalg.norm(Z)) if np.linalg.norm(Z)>0 else None)
    # Linear ramp with a pre-existing steady rate gives a constant lag. Same rank as the affine model.
    dr=.01
    a=np.exp(-1/6)
    z=-a*dr/(1-a)
    p=np.arange(480)*dr
    s=z
    v=[]
    for x in p:
        v.append(s-x)
        s=a*s+(1-a)*(x+dr)
    assert np.max(abs(np.array(v)-z))<1e-9
    d['ramp_with_history_rank']=int(np.linalg.matrix_rank(np.column_stack([np.ones_like(p),p,v]),tol=1e-9))
    assert d['ramp_with_history_rank']==2
    return d


if __name__=='__main__':
    assert __debug__
    print(json.dumps(main(),indent=2))
