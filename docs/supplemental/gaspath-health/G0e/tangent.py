"""Deterministic tests only. No site inputs and no learned parameters."""
import numpy as np

def scan(p,e,beta=0.):
    # p starts AFTER a relative power of zero. e has shape (B, chunks, channels).
    B,N=p.shape
    assert e.shape[:2]==(B,N//16) and N%16==0
    r=np.zeros_like(e[:,0],dtype=np.float64)
    v=np.zeros_like(r)
    res=np.zeros((B,N,e.shape[2],2))
    dp=np.diff(p,axis=1,prepend=0.)
    for t in range(N):
        rate=np.exp(beta*p[:,t:t+1])/6.
        a=np.exp(-rate)
        r=a*(r-dp[:,t:t+1]*e[:,t//16])
        v=a*v-p[:,t:t+1]*rate*r
        res[:,t,:,0]=r
        res[:,t,:,1]=v
    return res


def coefficient(p):
    B,N=p.shape
    k=N//16
    e=np.broadcast_to(np.eye(k),(B,k,k))
    Q=scan(p,e)
    return Q.reshape(B,k,16,k,2).mean(2)[...,1]


def fixtures():
    t=np.arange(480)
    hold=np.ones(480)
    turn=np.r_[np.linspace(0.,1.,21),.98,.95,.92,np.linspace(.90,0.,33),np.zeros(423)]
    assert len(turn)==480
    path=.6*np.sin(t/12)+.25*np.sin(t/4)
    late=np.where(t>=12,1.,0.)
    return np.stack([hold,-hold,turn,-turn,path,-path,0*hold,late])


def synthetic():
    p=fixtures()
    m=np.ones((len(p),30,1))
    X=scan(p,m)[:,:,0,:]
    r,v=X[...,0],X[...,1]
    h=1e-5
    fd=(scan(p,m,h)[:,:,0,0]-scan(p,m,-h)[:,:,0,0])/(2*h)
    err=float(np.abs(fd-v).max())
    assert err<1e-6
    assert not X[6].any() and abs(X[0,-1]).max()<1e-12
    assert abs(r[0,15]-r[7,15])>.1 and abs(v[0,15]-v[7,15])>.01
    # Just after a small reversal, the lag is still negative (state below equilibrium).
    assert p[2,21]<p[2,20] and r[2,21]<0
    assert np.max(abs(r[::2][:3]+r[1::2][:3]))<1e-9
    assert np.max(abs(v[::2][:3]-v[1::2][:3]))<1e-9
    K=coefficient(p)
    assert not np.triu(K,1).any()
    for i in range(1,31):
        alt=p.copy()
        alt[:,i*16:]+=4
        assert np.array_equal(K[:,:i],coefficient(alt)[:,:i])
    # A static quadratic term plus fixed smoothing also yields an even component.
    Q=scan(p**2,m)[:,:,0,0]
    assert np.max(abs(Q[::2][:3]-Q[1::2][:3]))<1e-9 and abs(Q).max()>0
    test=np.cos(np.arange(30*7).reshape(1,30,7)/13.)
    test=np.repeat(test,len(p),axis=0)
    Kdev=np.abs(K@test-scan(p,test)[...,1].reshape(len(p),30,16,-1).mean(2)).max()
    assert Kdev<1e-9
    return dict(fd_error=err,direct_error=Kdev,positive_step_last=float(abs(X[0,-1]).max()),
                before_turn=float(r[2,20]),after_turn=float(r[2,21]),
                at_same_level=[float(v[j,15]) for j in (0,7)])


def split(K,J,e):
    I=np.einsum('bkd,bkd->bk',J,K@e)
    O=(K@np.einsum('bid,bid->bi',J,e)[...,None])[...,0]
    T=np.zeros_like(I)
    for k in range(1,K.shape[1]):
        T[:,k]=np.einsum('bi,bid,bid->b',K[:,k,:k],J[:,k:k+1]-J[:,:k],e[:,:k])
    return I,O,T


if __name__=='__main__':print(synthetic())
