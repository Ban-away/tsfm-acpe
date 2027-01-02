"""CPU implementation for independent replay of each contrast and endpoint fits."""
from pathlib import Path
import numpy as np,csv,json,itertools
from scipy.signal import lfilter
D=Path('reports/balance01');R=Path('runs/balance01')
assert __debug__
def err(a,b,tol=1.e-6):
    x=abs(np.asarray(a)-np.asarray(b)).max()
    assert x<tol,x
    return x
def rows(k):
    with (D/(k+'.csv')).open() as fh:return list(csv.DictReader(fh))
def weighted(x,g):
    _,i,n=np.unique(g,return_inverse=True,return_counts=True)
    return np.bincount(i,x.reshape(len(i),-1).mean(1))/n
def check(row,x,y):
    mask=act if row['scope']=='active' else np.ones(len(act),bool)
    u=g[mask];w=f[mask]
    x=x[mask];y=y[mask]
    if row.get('target')=='segment_centered':
        _,i=np.unique(u,return_inverse=True)
        x=x-weighted(x,u)[i,None];y=y-weighted(y,u)[i,None]
    if row.get('target')=='signed_mean_abs':
        x=x.mean(1);y=y.mean(1)
    a,b=(weighted(abs(z),u) for z in (x,y))
    ci=np.percentile(np.random.default_rng(4601).choice(a-b,(5000,len(a))).mean(1),[2.5,97.5])
    err([a.mean(),b.mean(),a.mean()-b.mean(),*ci,100*(1-b.mean()/a.mean())],[float(row[k]) for k in ('ref','aug','gain','lo','hi','percent')],1.e-7)
    for k in range(4):
        j=w==k
        err(float(row['fold'+str(k)]),weighted(abs(x[j])-abs(y[j]),u[j]).mean(),1.e-8)
def reg(x,y,tr,limit):
    z=x[tr];t=y[tr]
    _,i,n=np.unique(g[tr],return_inverse=True,return_counts=True)
    w=1/n[i]/len(n);mu=w@z;sd=np.sqrt(w@((z-mu)**2)).clip(1e-6)
    z=np.c_[np.ones(len(i)),(z-mu)/sd];alpha=w.copy()
    ridge=np.diag([0.]+[.0053]*(z.shape[1]-1))
    for _ in range(10):
        h=z.T*alpha
        coef=np.linalg.solve(h@z+ridge,h@t)
        alpha=w*limit/np.maximum(abs(t-z@coef),limit)
    return coef[0]+((x[~tr]-mu)/sd)@coef[1:]
ep=np.load('runs/s46_codex/episodes.npz')
sel=ep['p']==0
g,f,act,x,c=[ep[k][sel] for k in ('g','folds','active','x','c')]
a=np.load('runs/anchor01/starts.npz')
l=a['y0'][a['p']==0]
v=np.load(R/'sample.npz')
o=v['h']
power=x[:,:,0].astype(float)
def blocks(y):return y[:,320:].astype(float).reshape(len(g),30,16).mean(2)
def offset(y):return y-y[:,312:320].mean(1,keepdims=True)
wp=np.c_[c,l[:,:2],o[:,1,9]]
eq=np.column_stack([wp[:,i]*wp[:,j] for i,j in itertools.combinations_with_replacement(range(6),2)])
dp=o[:,1]-o[:,0]
extra=np.c_[wp[:,3:],o[:,1,8],dp[:,13:15]*np.pi**2/1800,(o[:,1,5]+o[:,1,6])/2,(dp[:,5]+dp[:,6])/2,(o[:,1,0]+o[:,1,1])/2,(dp[:,0]+dp[:,1])/2,eq]
S=np.array([-.5,-.5,.5,.5])
H=np.c_[o[:,1,:4]@S,dp[:,:4]@S]
path=np.load('runs/s45_codex/path.npz')
results={};replay=0.;refit=0.;count=0;seen=np.zeros(len(f),int)
for k in range(4):
    src=np.load(R/f'out{k}.npz')
    tr=f!=k
    assert np.array_equal(src['te'],np.flatnonzero(~tr)) and not set(g[tr])&set(g[~tr])
    seen[~tr]+=1
    C=path['B'][k];knots=path['K'][k]
    hinge=offset(np.stack([power,*[np.maximum(power+c[:,0,None]-z,0) for z in knots],power*(c[:,1,None]-20)/10,power*(c[:,2,None]-100)/5],-1))
    r=np.exp(-1/6)
    smooth=lambda z:lfilter([1-r],[1,-r],z-z[:,:1],axis=1)+z[:,:1]
    slow=np.empty_like(hinge);slow[:,0]=hinge[:,0]
    for j in range(1,800):slow[:,j]=slow[:,j-1]*r+hinge[:,j]*(1-r)
    driver=(hinge@C).astype('f');driver[:,:,2]=(offset(slow)@C[:,2]).astype('f')
    dev=x[:,:320,1:]-driver[:,:320]
    levels=(16,32,64,128,320)
    base=np.c_[c,*[x[:,320-i:320].mean(1) for i in levels],*[dev[:,-i:].mean(1) for i in levels],dev[:,-16:,2],extra]
    sm=blocks(offset(smooth(power)));dv=blocks(driver[:,:,2]);ctx=(c-[5000,20,100])/[1000,10,5]
    common=np.dstack([sm,sm[:,:,None]*ctx[:,None,:],dv,np.cumsum(dv,axis=1)/np.arange(1,31),np.diff(dv,axis=1,prepend=0.)])
    y=blocks(x[:,:,3])-dv
    for label,val in [('oilR',v['ret']),('changeR',y),('changeT',y),('levelR',y+l[:,2,None]),('levelT',y+l[:,2,None])]:
        col=common if label.endswith('R') else np.dstack((common,src['net']))
        for add,h in [('',base),('H',np.c_[base,H])]:
            key=label+add
            co=src['beta'+key]
            cut=1+h.shape[1]
            est=co[:,0]+h[~tr]@co[:,1:cut].T+(col[~tr]*co[None,:,cut:]).sum(2)
            replay=max(replay,err(val[~tr]-est,src[key]))
            if key not in results:results[key]=np.zeros_like(y)
            results[key][~tr]=val[~tr]-est
            for j in [0,29]:
                e=reg(np.c_[h,col[:,j]],val[:,j],tr,.15 if label.startswith('change') else 1.)
                refit=max(refit,err(e,est[:,j],1.e-5));count+=1
    print('cpu',k,replay,refit)
assert (seen==1).all() and count==80
for row in rows('effects')+rows('decomposition'):
    a=row['method']
    ref=v['ret']-o[:,1:2,4] if row.get('target')=='persistence_vs_aug' else results[a]
    check(row,ref,results[a+'H'])
for row in rows('interaction'):
    j=(act if row['scope']=='active' else f>=0)
    l=row['measure']
    net=sum(sign*weighted(abs(results[l+key][j]),g[j]) for sign,key in [(1,'T'),(-1,'TH'),(-1,'R'),(1,'RH')])
    ci=np.percentile(np.random.default_rng(4601).choice(net,(5000,len(net))).mean(1),[2.5,97.5])
    err([net.mean(),*ci],[float(row[k]) for k in ('net','lo','hi')],1.e-8)
checkdata=dict(replay_1200=float(replay),cpu_refits=count,max_refit=float(refit),unique_windows=int(seen.sum()),tables_checked=3)
print('PASS',checkdata)
(D/'verification.json').write_text(json.dumps(checkdata,indent=2)+'\n')
