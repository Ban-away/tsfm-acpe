"""Independent numerical verification and post-result descriptive attribution only.
No tuning, selection of test windows by scores or inferential claims on new endpoints.
"""
import numpy as np,pandas as pd
from pathlib import Path
from prepare import R,S,amp
D=Path('reports/anchor01')
a=dict(np.load(R/'starts.npz'))
g=a['g'];p=a['p'];fit=p==0
X=(a['c']-[5000,20,100])/[1000,10,5]
h=a['h'].astype(float)
# Independent order, means, standardization, intercept and augmented least squares.
X=np.column_stack([X,*[X[:,i]*X[:,j] for j in range(3) for i in range(j+1)],
                   *[h[:,i:i+16].mean(1) for i in range(0,320,16)],h[:,-16:].reshape(len(h),64)])
def weights(k):
    _,b,c=np.unique(k,return_inverse=True,return_counts=True)
    return 1/(len(c)*c[b])
def verify_arm(m):
    out=[]
    for j in range(3):
        x=X if m=='base' else np.c_[X,np.load(R/(m+'.npz'))['z'][:,j,:]]
        w=weights(g[fit])
        u=np.average(x[fit],weights=w,axis=0)
        s=np.sqrt(np.average((x[fit]-u)**2,weights=w,axis=0)).clip(1e-6)
        Z=np.c_[np.ones(len(g)),(x-u)/s]
        reg=np.sqrt(.0053)*np.eye(Z.shape[1])[1:]
        level=a['y0'][fit,j];y0=level.mean()
        b=np.linalg.lstsq(np.vstack([Z[fit]*np.sqrt(w[:,None]),reg]),np.r_[(level-y0)*np.sqrt(w),np.zeros(len(reg))],rcond=None)[0]
        out.append(a['y0'][:,j]-(Z@b+y0))
    return np.stack(out,1)
def q99(a,w):
    j=a.argsort()
    return a[j[np.searchsorted(w[j].cumsum(),.99)]]
decomp=pd.read_csv(D/'decomposition.csv')
perf=pd.read_csv(D/'performance.csv')
rates=pd.read_csv(D/'alarms.csv')
limits=pd.read_csv(D/'limits.csv').set_index('method')
rows=[];mae={};ne=0
for m in ('base','external','internal'):
    e=verify_arm(m)
    for phase,tag in enumerate(['sealed','original','other'],1):
        f=np.load(S/(tag+'.npz'))
        ix=p==phase
        v=f['parallel_pre'] if phase==1 else f['blocks_parallel_pre'][f['phase']==2].mean(1)
        z=v+e[ix]
        ok=a['support'][ix]
        if phase==1:
            w=weights(g[ix][ok]);x=abs(z[ok]);L=np.array([q99(y,w) for y in x.T])
            B=q99((x/L).max(1),w)
            np.testing.assert_allclose(L*B,limits.loc[m,['N','P','T']].values.astype(float),atol=1e-7,rtol=0)
            continue
        for k in ['supported','active']:
            q=ok if k=='supported' else ok&a['active'][ix]
            y=z[q];t=g[ix][q];ee=e[ix][q];vv=v[q]
            w=weights(t)
            sel=lambda df:df[(df.clock==tag)&(df.scope==k)&(df.method==m)]
            values=w@abs(y)
            np.testing.assert_allclose(values,sel(perf)[['N','P','T']].values[0],atol=1e-7,rtol=0)
            np.testing.assert_allclose(w@(ee*ee),sel(decomp).level_mse.values,atol=1e-7,rtol=0)
            loss=(abs(y)/amp).mean(1)
            mae[m,tag,k]=np.array([loss[t==u].mean() for u in np.unique(t)])
            alarm=(abs(y)/L>B).any(1)
            signed=[]
            for typ in ('pre','step','ramp'):
                for j in range(3):
                    prob=0.
                    for sign in (-1,1):
                        start=a['y0'][ix][q,j]
                        observed=start+vv[:,j]
                        predicted=start-ee[:,j]
                        delta=sign*amp[j]*(np.arange(1,481).mean()/480 if typ=='ramp' else 1)
                        r=observed+delta-predicted
                        np.testing.assert_allclose(r-y[:,j],delta,rtol=0,atol=1e-8)
                        prob+=.5*(w@((sign*r/L[j]>B)&~alarm))
                    signed.append(prob)
            np.testing.assert_allclose(np.r_[w@alarm,signed],sel(rates).iloc[0,5:].values.astype(float),atol=1e-9,rtol=0)
            ne+=1
            if k!='supported':continue
            for j,sensor in enumerate('NPT'):
                u=ee[:,j]
                mean2=np.mean([u[t==v0].mean()**2 for v0 in np.unique(t)])
                within=np.mean([u[t==v0].var() for v0 in np.unique(t)])
                mse=w@(u*u)
                assert abs(mse-mean2-within)<1e-7
                rows.append([tag,m,sensor,np.sqrt(mse),np.sqrt(w@(vv[:,j]**2)),mean2/mse,
                   np.sqrt(within),w@(abs(y[:,j])/L[j]>B),w@((abs(y[:,j])/L[j]>B)&((abs(y)/L>B).sum(1)==1))])
for tag in ('original','other'):
    for k in ('supported','active'):
        v=mae['internal',tag,k]-mae['external',tag,k]
        b=np.random.default_rng(4601).choice(v,(5000,len(v)))
        d=pd.read_csv(D/'effects.csv')
        record=d[(d.clock==tag)&(d.scope==k)&(d.reference=='external')].iloc[0]
        np.testing.assert_allclose(np.quantile(b.mean(1),[.025,.975]),[record.low,record.high],rtol=0,atol=1e-8)
assert ne==12
df=pd.DataFrame(rows,columns='clock method sensor start_rmse dynamic_rmse segment_mean_square_share within_rms channel_bg sole_bg'.split())
print(df[df.method=='internal'].to_string(index=False))
df.to_csv(D/'audit.csv',index=False,float_format='%.13g')
print('verified',ne,'conditions')
