"""Fold inputs. Calibrating and later rows excluded before calculations."""
from encode import s,R,D,guard,save,np
from itertools import combinations
from split45 import estimate,signals
from scipy.spatial import cKDTree
from scipy.signal import lfilter
from fit46 import pieces

def init():
    a=s.fit_data()
    with np.load('runs/s46_codex/episodes.npz') as f:
        fit=f['p']==0
        assert np.array_equal(np.flatnonzero(fit),a['fit'])
        assert np.min(np.diff(np.sort(f['t'][fit])))>=800
        assert f['t'][fit].max()+800<=f['t'][~fit].min()
        assert not set(a['g'])&set(f['g'][~fit])
        assert np.array_equal(f['g'][fit],a['g']) and np.array_equal(f['folds'][fit],a['fold'])
        a.update({k:f[k][fit] for k in ('x','c','active')})
        assert np.array_equal(a['active'],np.ptp(a['x'][:,312:,0].astype(float),1)>f['cut'])
    assert a['active'].sum()==210 and len(set(a['g'][a['active']]))==21
    return a


def maps(a):
    with np.load('runs/s36_codex/bench.npz') as z:
        fit=z['p']==0
        raw={k:z[k][fit] for k in ('x','c','g')}
    with np.load('runs/s44_codex/basis.npz') as z:Y=z['Y'][fit]
    with np.load('runs/s45_codex/path.npz') as z:knots,beta=z['K'],z['B']
    groups=np.unique(raw['g'])
    assert len(groups)==28 and set(a['g'])<=set(groups)
    assert np.array_equal(np.searchsorted(groups,a['g'])%4,a['fold'])
    fold=np.searchsorted(groups,raw['g'])%4
    out={}
    for cut in [(i,) for i in range(4)]+list(combinations(range(4),2)):
        tr=np.flatnonzero(~np.isin(fold,cut))
        src=set(raw['g'][tr])
        assert len(src)==28-7*len(cut) and not src&set(a['g'][np.isin(a['fold'],cut)])
        k=np.quantile(raw['c'][tr,0],[.2,.4,.6,.8])
        b=estimate(raw,Y,tr,k)
        if len(cut)==1:
            assert np.max(abs(knots[cut[0]]-k))<1e-8 and np.max(abs(beta[cut[0]]-b))<1e-8
        out[cut]=(k,b)
    return out


def drive(x,c,K,b):
    X,H=signals(dict(x=x,c=c),slice(None),K)
    driver=np.concatenate((X@b[:,:2],H@b[:,2:]),2).astype('f')
    # Equilibrium difference F(P_t) - F(P0), not the average of F over the previous eight.
    p=x[:,320:,0].astype(float)
    v=c[:,0,None,None].astype(float)
    delta=np.maximum(v+p[:,:,None]-K,0)-np.maximum(v-K,0)
    u=p*b[0,2]+delta@b[1:5,2]+p*((c[:,1:2]-20)/10*b[5,2]+(c[:,2:3]-100)/5*b[6,2])
    def block(y):return y.reshape(len(y),30,16).mean(2)
    def lag(y):
        r=np.exp(-1/6)
        return lfilter([1-r],[1,-r],y,axis=1)-y
    rel=p/60.
    features=np.stack([block(u),block(u)**2,block(rel**2),block(lag(rel)),block(lag(rel**2))],2)
    return driver,features


def fold_data(a,maps,k):
    tr,te,x=s.fold(k,a)
    n=len(a['g'])
    driver=np.empty((n,800,3),'f')
    v=np.empty((n,30,5))
    for j in range(4):
        co=maps[tuple(sorted({k,j}))]
        ix=np.flatnonzero(a['fold']==j)
        for start in range(0,len(ix),192):
            ids=ix[start:start+192]
            driver[ids],v[ids]=drive(a['x'][ids],a['c'][ids],*co)
        pick=ix[::401]
        for stop in range(1,31):
            mod=a['x'][pick].copy()
            r=320+16*stop
            mod[:,r:,0]+=250
            mod[:,320:,1:]=1e4
            w,t=drive(mod,a['c'][pick],*co)
            assert np.max(abs(w[:,:r]-driver[pick,:r]))<1.e-6 and np.max(abs(t[:,:stop]-v[pick,:stop]))<1.e-9
    hist=a['x'][:,:320,1:]-driver[:,:320]
    gap=max(abs(x-hist[tr]).max(),abs(a['h'][te]-hist[te]).max())
    assert gap<.001,gap
    obs=a['x'].copy()
    obs[:,320:,1:]=0
    A,_,Z,V,_=pieces(dict(x=obs,c=a['c'],driver=driver))
    y=a['x'][:,320:,1:].astype(float).reshape(n,30,16,3).mean(2)-V
    assert max(abs(r[te]-a[key][te]).max() for key,r in [('a',A),('z',Z),('v',V),('y',y)])<1.e-6
    h=hist[:,:,2]
    short=np.c_[h[:,-16:],np.column_stack([h[:,-b:].mean(1) for b in (16,32,64,128,320)])]
    return dict(A=A,Z=Z,V=V,y=y,tail=hist[:,-16:],short=short,v=v,gap=gap)


def support(a,k,v):
    tr=a['fold']!=k
    g=a['g'][tr]
    w=s.old.weights(g)
    seen=[]
    for j in range(30):
        full=np.c_[a['c'],v[:,j,0]]
        mean=w@full[tr]
        scale=np.sqrt(w@(full[tr]-mean)**2).clip(1.e-8)
        x=(full-mean)/scale
        ref=x[tr]
        dist=np.empty(len(g))
        for id in np.unique(g):
            e=g==id
            dist[e]=cKDTree(ref[~e]).query(ref[e])[0]
        order=np.argsort(dist)
        limit=dist[order][np.searchsorted(np.cumsum(w[order]),.95)]
        seen.append(cKDTree(ref).query(x[~tr])[0]<=limit)
    return np.array(seen).T


def main():
    lock=guard('prepare')
    a=init()
    m=maps(a)
    src=s.old.sig(D/'protocol.md',D/'prepare.py',s.R/'design.npz')
    for k in range(4):
        if (R/f'input{k}.npz').exists():
            with np.load(R/f'input{k}.npz') as z:assert str(z['src'])==src
            continue
        d=fold_data(a,m,k)
        eligible=support(a,k,d['v'])
        save('input'+str(k),**d,eligible=eligible,src=src)
        print('input verified',k,eligible.shape,d['gap'],flush=True)


if __name__=='__main__':main()
