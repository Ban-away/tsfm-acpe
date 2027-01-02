"""Replay every prediction, independently fit first and last blocks with NumPy and recompute segment statistics."""
import numpy as np
from pathlib import Path
import hashlib,json,csv
from scipy.signal import lfilter
D=Path('reports/intake02');R=Path('runs/intake02')
assert __debug__
def check(x,y,tol=1e-8):
    q=np.max(np.abs(np.asarray(x)-np.asarray(y)))
    assert q<tol,(q,tol)
    return q
def read(k):
    return list(csv.DictReader((D/(k+'.csv')).open()))
a=np.load('runs/s46_codex/episodes.npz')
p=a['p']==0
g=a['g'][p];x=a['x'][p];c=a['c'][p];f=a['folds'][p];active=a['active'][p]
q=np.load('runs/s45_codex/path.npz')
v=np.load(R/'raw_blocks.npy')
verify=json.loads((D/'audit.json').read_text())
ids=np.unique(g)
assert len(ids)==27 and all(len(set(f[g==k]))==1 for k in ids)
assert np.max(abs(x[:,312:320].mean(1)))<.001
P=x[:,:,0].astype(float)
def center(x):return x-x[:,312:320].mean(1,keepdims=True)
def mean30(x):return x[:,320:].reshape(len(g),30,16,-1).astype(float).mean(2)
def refit(X,y,idx,w):
    U=X[idx];mu=w@U
    std=np.sqrt(w@(U-mu)**2).clip(1.e-6)
    U=np.c_[np.ones(len(U)),(U-mu)/std];Y=y[idx]
    scale=w.copy()
    diag=np.diag([0.]+[.0053]*(U.shape[1]-1))
    for _ in range(10):
        t=U.T*scale
        co=np.linalg.solve(t@U+diag,t@Y)
        scale=w/np.maximum(1.,abs(Y-U@co))
    return co[0]+((X[~idx]-mu)/std)@co[1:]
out={};refit_max=0.;replay_max=0.;pulse=np.zeros_like(active,int)
for k in range(4):
    pred=np.load(R/f'res{k}.npz')
    tr=f!=k
    train,ix,cnt=np.unique(g[tr],return_inverse=True,return_counts=True)
    wt=1./(len(train)*cnt[ix])
    assert not set(train)&set(g[~tr])
    pulse[~tr]+=1
    hinge=center(np.stack([P,*[np.maximum(P+c[:,0,None]-a,0) for a in q['K'][k]],P*(c[:,1,None]-20)/10,P*(c[:,2,None]-100)/5],-1))
    slow=np.empty_like(hinge);slow[:,0]=hinge[:,0]
    r=np.exp(-1/6)
    for j in range(1,800):slow[:,j]=slow[:,j-1]*r+hinge[:,j]*(1-r)
    drift=(hinge@q['B'][k]).astype('f')
    drift[:,:,2]=(center(slow)@q['B'][k,:,2]).astype('f')
    hist=x[:,:320,1:]-drift[:,:320]
    H=np.column_stack([c,*[x[:,320-j:320].mean(1) for j in (16,32,64,128,320)],
        *[hist[:,-j:].mean(1) for j in (16,32,64,128,320)],hist[:,-16:,1]])
    drv=mean30(drift)[:,:,1]
    y=mean30(x)[:,:,2]-drv
    power=mean30(P)[:,:,0]
    ctx=(c-[5000,20,100])/[1000,10,5]
    z=np.dstack((power,power[:,:,None]*ctx[:,None,:],drv,np.cumsum(drv,axis=1)/np.arange(1,31),np.diff(drv,axis=1,prepend=0.)))
    delta=v[:,1:]-v[:,0:1]
    tested=set()
    for name in ('RC','RB','TC','TB'):
        for added in (False,True):
            key=name+('plus' if added else '')
            extra=([7,6,5,8] if name.endswith('C') else [7,6])+([1] if added else [])
            zz=np.dstack((z,pred['net'],delta[:,:,extra])) if name[0]=='T' else np.dstack((z,delta[:,:,extra]))
            co=pred['beta'+key]
            estimate=co[:,0]+H[~tr]@co[:,1:55].T+(zz[~tr]*co[None,:,55:]).sum(2)
            replay_max=max(replay_max,check(y[~tr]-estimate,pred[key],2e-6))
            if added:check(float(np.median(co[:,-1])),verify['slope'][name][k])
            for j in [0,29]:
                ref=refit(np.c_[H,zz[:,j]],y[:,j],tr,wt)
                refit_max=max(refit_max,check(ref,estimate[:,j],2.e-6))
            if key not in out:out[key]=np.zeros((len(g),30))
            out[key][~tr]=pred[key]
            tested.add(key)
    assert len(tested)==8
    print('independent fits',k,'max forecast diff',refit_max,flush=True)
assert (pulse==1).all()
def metrics(r,s,mask,row):
    ids,inv,n=np.unique(g[mask],return_inverse=True,return_counts=True)
    def per(z):return np.bincount(inv,abs(z[mask]).mean(1))/n
    a,b=per(r),per(s)
    ci=np.percentile(np.random.default_rng(4601).choice(a-b,size=(5000,len(a))).mean(1),[2.5,97.5])
    check([a.mean(),b.mean(),(a-b).mean(),*ci,100*(a.mean()-b.mean())/a.mean()],
        [float(row[key]) for key in ('ref','add','net','lo','hi','reduction_pct')])
    for k in range(4):
        h=mask&(f==k)
        seg,i,n=np.unique(g[h],return_inverse=True,return_counts=True)
        check((np.bincount(i,(abs(r[h])-abs(s[h])).mean(1))/n).mean(),float(row['net_fold'+str(k)]))
for name,mask in [('all',np.ones(len(g),bool)),('active',active)]:
    for row in read('effect'):
        if row['scope']==name:
            m=row['design']
            metrics(out[m],out[m+'plus'],mask,row)
    r=v[:,:,1]-v[:,:,0]-v[:,:,2]
    select=lambda k:next(row for row in read(k) if row['scope']==name)
    metrics(delta[:,:,1],r[:,1:]-r[:,0:1],mask,select('dynamic'))
    valid=(v[mask,1:,9]<=v[mask,:1,10]+1.e-9)&(v[mask,1:,10]>=v[mask,:1,9]-1.e-9)
    assert valid.sum()==int(select('closure')['compatible'])
    check(100*np.mean([valid[g[mask]==i].mean() for i in np.unique(g[mask])]),float(select('closure')['compatible_seg_pct']))
print('all checks passed',refit_max,replay_max)
(D/'verification.json').write_text(json.dumps(dict(cpu_fits=64,readout_replay=960,folds=4,
             replay_max_kpa=float(replay_max),cpu_fit_max_kpa=float(refit_max),distinct=8719),indent=2)+'\n')
