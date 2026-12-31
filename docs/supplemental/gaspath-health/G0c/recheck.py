"""Independent numerical check of the diagnostic. No new forecasting model."""
from common import *
from scipy.linalg import lstsq
import json


def main():
    x,g,fold,active,c=archive()
    # Explicit recurrence instead of lfilter. Center with an orthonormal basis instead of covariance.
    p=x[:,:,0]
    state=np.repeat(p[:,:1],2,axis=1)
    a=np.exp(-1./np.array([1.,6.]))
    v=np.empty((len(g),480,5))
    for t in range(800):
        state=a*state+(1-a)*p[:,t,None]
        if t>=320:
            v[:,t-320,:2]=state-p[:,t,None]
            v[:,t-320,2:]=x[:,t,1:]
    for i in range(len(g)):
        b=np.column_stack([np.ones(480),p[i,320:]])
        v[i]-=b@np.linalg.lstsq(b,v[i],rcond=None)[0]
    Y=v[:,:,2:]
    table=json.loads((out/'dynamic.json').read_text())
    errs={'static':np.linalg.norm(Y,axis=1)/np.sqrt(480)}
    max_gap=0.
    for m,name in [(1,'one'),(2,'both')]:
        buf=np.zeros_like(Y)
        for k in range(4):
            tr=fold!=k
            _,inv,cnt=np.unique(g[tr],return_inverse=True,return_counts=True)
            w=np.sqrt(1/cnt[inv])[:,None,None]
            X=v[:,:,:m]
            b=lstsq((X[tr]*w).reshape(-1,m),(Y[tr]*w).reshape(-1,3),lapack_driver='gelsy')[0]
            buf[~tr]=X[~tr]@b
            if m==2:
                max_gap=max(max_gap,float(abs(b-np.array(table['coef'][k])).max()))
        errs[name]=np.linalg.norm(Y-buf,axis=1)/np.sqrt(480)
    for r in table['rows']:
        z=active if r['scope']=='active' else np.ones(len(g),bool)
        _,inv,n=np.unique(g[z],return_inverse=True,return_counts=True)
        a,b=[np.bincount(inv,weights=errs[r[key]][z,'NPT'.index(r['channel'])])/n for key in ('base','model')]
        draw=np.random.default_rng(4601).choice(b-a,size=(5000,len(n)),replace=True)
        lo,hi=np.percentile(draw.mean(1),[2.5,97.5])
        max_gap=max(max_gap,abs(lo-r['low']),abs(hi-r['high']),abs(a.mean()-r['ref']),abs(b.mean()-r['alt']))
    assert max_gap<1.e-8
    safe_save('recheck.json',dict(rows=len(table['rows']),max_gap=max_gap))


if __name__=='__main__':
    assert __debug__ and out.resolve()==Path.cwd()/out
    main()
