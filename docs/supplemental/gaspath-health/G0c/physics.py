"""In-place offline identifiability audit. Uses existing caches only. No telemetry export."""
from pathlib import Path
import hashlib, json, sys, os
import numpy as np
from scipy.spatial import cKDTree
from scipy.signal import lfilter

out = Path('runs/g0c')


def cache(path, code):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(4 << 20), b''):
            h.update(buf)
    assert h.hexdigest() == code
    return np.load(path, allow_pickle=False)


def safe_save(name, value):
    data = json.dumps(value, indent=2, allow_nan=False, default=lambda n: n.item())
    with (out/name).open('x') as f:
        f.write(data+'\n')


def stable():
    with cache('runs/s20_codex/stable.npz','32ae2a2a83d7a542115ccaa3d6939785e887848c00bde90db85237b6db5b3daa') as f:
        g,first,last,p,t=f['a'].T
        x=f['hist'][:,-30:,:3].mean(1)
    assert np.array_equal(np.bincount(p),[1306,3109,6290]) and np.min(np.diff(t))>=65
    tol=np.array([200.,2.,.5])
    rows=[]
    def common_pair(a,b):
        if x[b,0].max()-x[a,0].min()<=400: return False
        for i in a:
            pick=b[x[b,0]>x[i,0]+400]
            if len(pick) and (abs(x[pick,1:]-x[i,1:])<=tol[1:]).all(1).any():return True
        return False
    for prev,now,expected in [(0,1,259),(0,2,51),(1,2,4696)]:
        u=np.flatnonzero(p==prev)
        v=np.flatnonzero(p==now)
        assert last[u].max()<first[v].min() and not set(g[u])&set(g[v])
        near={}
        tree=cKDTree(x[u]/tol)
        for i in v:
            j=u[tree.query_ball_point(x[i]/tol,1+1e-10,p=np.inf)]
            j=j[(abs(x[j]-x[i])<=tol).all(1)]
            h=np.unique(g[j])
            if len(h)>=3:near[i]={s:j[g[j]==s] for s in h}
        assert len(near)==expected
        ids=np.array(list(near))
        groups=np.unique(g[ids])
        counts=np.zeros(4,int)
        for k in groups:
            pool=ids[g[ids]==k]
            pool=pool[np.argsort(x[pool,0])]
            if np.ptp(x[pool,0])<=400: continue
            counts[0]+=1
            stage=0
            for i in pool:
                later=pool[x[pool,0]>x[i,0]+400]
                for j in later[(abs(x[later,1:]-x[i,1:])<=tol[1:]).all(1)]:
                    stage=max(stage,1)
                    both=near[i].keys()&near[j].keys()
                    if len(both)<3:continue
                    stage=max(stage,2)
                    n=0
                    for h in both:
                        n+=common_pair(near[i][h],near[j][h])
                        if n==3:break
                    if n==3:
                        stage=3
                        break
                if stage==3:break
            counts[1:1+stage]+=1
        rows.append(dict(pair=f'{prev}-{now}',windows=len(v),matched=len(near),
                         segments=len(groups),span=counts[0],environment=counts[1],
                         shared=counts[2],bilateral=counts[3]))
    return rows


def fit_only():
    # npz members are read as whole arrays. No held-out values enter the diagnostic.
    with cache('runs/s46_codex/episodes.npz','25f10aac6cff832745789b1984188483f06b41ef3e44f2ac553862236722e4b5') as f:
        i=np.flatnonzero(f['p']==0)
        g,fold,t,active=(f[k][i] for k in ('g','folds','t','active'))
        assert len(i)==8719 and len(np.unique(g))==27 and np.diff(np.sort(t)).min()>=1800
        assert np.array_equal(np.bincount(fold),[1964,3397,1702,1656])
        assert active.sum()==210 and len(np.unique(g[active]))==21
        x=f['x'][i].astype(np.float64)
        assert np.array_equal(np.ptp(x[:,312:,0],axis=1)>float(f['cut']),active)
    for k in range(4):assert not set(g[fold==k])&set(g[fold!=k])
    return x,g,fold,active


def lag(p,tau):
    a=np.exp(-1./tau)
    return lfilter([1-a],[1,-a],p-p[:,:1],axis=1)+p[:,:1]-p


def remove(p,z):
    p=p-p.mean(1,keepdims=True)
    y=z-z.mean(1,keepdims=True)
    norm=(p*p).sum(1,keepdims=True)
    beta=np.einsum('nt,ntc->nc',p,y)/np.where(norm>0,norm,1)
    return y-p[:,:,None]*beta[:,None,:]


def compare(a,b,keys,folds):
    delta=b-a
    boot=np.random.default_rng(4601).integers(len(a),size=(5000,len(a)))
    ci=np.quantile(delta[boot].mean(1),[.025,.975])
    fav=sum(float(delta[folds==k].mean())<0 for k in np.unique(folds))
    return dict(n=len(keys),ref=a.mean(),alt=b.mean(),delta=delta.mean(),
                low=ci[0],high=ci[1],gain=1-b.mean()/a.mean(),folds=fav,wins=(delta<0).sum())


def scores(loss,g,f,active,contrasts):
    rows=[]
    for name,mask in [('all',np.ones(len(g),bool)),('active',active)]:
        keys=np.unique(g[mask])
        folds=np.array([f[g==j][0] for j in keys])
        agg={m:np.stack([l[(g==j)&mask].mean(0) for j in keys]) for m,l in loss.items()}
        for a,b in contrasts:
            for i in range(agg[a].shape[1]):
                rows.append(dict(scope=name,model=b,base=a,channel='NPTJ'[i],
                                 **compare(agg[a][:,i],agg[b][:,i],keys,folds)))
    return rows


def seconds():
    x,g,f,active=fit_only()
    power=x[:,:,0]
    P=power[:,320:]
    u=np.stack([lag(power,tau)[:,320:] for tau in [1,6]],axis=2)
    L=remove(P,u)
    Y=remove(P,x[:,320:,1:])
    tx=P[::37]
    ty=x[::37,320:,1:]
    test=remove(tx,ty+3+.07*tx[:,:,None])
    err=abs(test-Y[::37]).max()
    assert err<1e-9
    change=np.zeros_like(Y)
    def loss(z):return np.sqrt((z**2).mean(1))
    losses={'static':loss(Y)}
    weights=[]
    for m,tag in [(1,'one'),(2,'both')]:
        for k in range(4):
            train=f!=k
            a=L[train,:,:m]
            _,rev,n=np.unique(g[train],return_inverse=True,return_counts=True)
            w=1./n[rev]
            # segment-equivalent fit, both N and T and pressure retain physical units
            H=np.einsum('nti,ntj,n->ij',a,a,w)
            B=np.einsum('nti,ntj,n->ij',a,Y[train],w)
            assert np.linalg.cond(H)<1.e8
            beta=np.linalg.solve(H,B)
            change[~train]=L[~train,:,:m]@beta
            if m==2:weights.append(beta.tolist())
        losses[tag]=loss(Y-change)
    rows=scores(losses,g,f,active,[('static','one'),('one','both'),('static','both')])
    return dict(affine_error=err,coef=weights,rows=rows)


if __name__=='__main__':
    assert __debug__ and os.environ['GASPATH_SCRATCH'] and out.resolve()==Path.cwd()/out
    for key,fn in [('span',stable),('dynamic',seconds)]:
        if (out/(key+'.json')).exists():raise FileExistsError(key)
        safe_save(key+'.json',fn())
        print('complete',key)
