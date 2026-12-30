import common54 as s, learner47 as L, numpy as np, pandas as pd
import sys,itertools,time,fcntl
from pathlib import Path
from split45 import estimate,apply
T=L.torch
R=Path('runs/s59_tcn')
D=Path('reports/s59_tcn')
pairs=list(itertools.combinations(range(4),2))
sets=pairs+[(k,) for k in range(4)]
rates=[.0005,.002,.005]
seeds=[42,123,789]
def ident(k):return ''.join(map(str,k))
def digest():return s.old.sig(D/'protocol.md',D/'train.py',s.old.D/'learner47.py',s.old.D/'math47.py',D/'fast.py',Path('reports/s45_codex/split45.py'),s.R/'prepared.npz')
def save(path,**kw):
 tmp=path.with_suffix('.tmp.npz')
 np.savez(tmp,**kw);tmp.replace(path)
def put(path,obj):
 tmp=path.with_suffix('.tmp')
 T.save(obj,tmp);tmp.replace(path)
def write(key,df):
 assert len(df)>0 and df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all()
 tmp=D/(key+'.tmp');df.to_csv(tmp,index=False,float_format='%.16g');tmp.replace(D/(key+'.csv'))
def path(k):return R/('set'+ident(k)+'.npz')
def prepare():
 s.frozen(True);s.old.assert_ready()
 dest=R/'ready'
 if dest.exists():assert dest.read_text()==digest();return
 a=np.load('runs/s36_codex/bench.npz')
 ai=np.flatnonzero(a['p']==0);m={x:a[x][ai] for x in ('g','c','x')}
 Y=np.load('runs/s44_codex/basis.npz')['Y'][ai]
 M=np.unique(m['g']);assert len(M)==28
 d=np.load('runs/s46_codex/episodes.npz');p=d['p'];i=np.flatnonzero(p==0)
 assert len(i)==8719 and not set(M)&set(d['g'][p!=0])
 b={x:d[x][i] for x in ('g','c','x','folds')}
 g=b['g'];f=b['folds']
 assert len(set(g))==27 and np.array_equal(i,np.load(s.old.R/'foldindex.npz')['train'])
 assert all(set(g[f==j])<=set(M[j::4]) for j in range(4))
 rows=[]
 for k in sets:
  held=np.concatenate([M[j::4] for j in k])
  tr=np.flatnonzero(~np.isin(f,k));v=np.flatnonzero(np.isin(f,k))
  u=np.flatnonzero(~np.isin(m['g'],held))
  assert not (set(m['g'][u])|set(g[tr]))&set(held)
  assert set(g[v])<=set(held) and set(g[tr])<=set(m['g'][u])
  knots=np.quantile(m['c'][u,0],[.2,.4,.6,.8])
  coef=estimate(m,Y,u,knots)
  w=np.concatenate([apply(b,j,knots,coef).astype('f') for j in np.array_split(np.arange(len(i)),48)])
  x=b['x'][:,:320,1:]-w[:,:320]
  y=(b['x'][:,320:,1:]-w[:,320:]).reshape(-1,30,16,3).mean(2)
  if len(k)==1:
   a0=np.load(s.old.R/f'fold{k[0]}.npz')
   assert np.array_equal(a0['train'],i[tr]) and np.array_equal(a0['test'],i[v])
   assert np.array_equal(x[tr],a0['history']) and np.array_equal(y[tr],a0['target'])
   assert np.array_equal(w[v],d['driver'][i[v]])
  save(path(k),x=x,y=y,g=g,fold=f,tr=tr,ix=i)
  rows.append(['held'+ident(k),len(u),len(set(m['g'][u])),len(tr),len(set(g[tr])),len(v),len(set(g[v])),0])
  print('verified split',rows[-1])
 write('splits',pd.DataFrame(rows,columns='exclude map_windows map_groups train_windows train_groups held_windows held_groups overlap'.split()))
 dest.write_text(digest())
def ck(k,seed,r,ep):return R/f'weights_{ident(k)}_{seed}_{r}_{ep}.pt'
def file(k,seed,r):return R/f'curve_{ident(k)}_{seed}_{r}.npz'
def load(k):
 a=dict(np.load(path(k)))
 tr=a['tr'];f=a['fold']
 return (L.T(a['x'][tr]),L.T(a['y'][tr]),L.weights(a['g'][tr]),
  [(j,L.T(a['x'][f==j]),L.T(a['y'][f==j]),L.T(L.weights(a['g'][f==j])),len(set(a['g'][f==j]))) for j in k])
def learn(k,seed,r,dat,epochs=80):
 x,y,w,vals=dat
 T.manual_seed(seed)
 net=L.Two(L.TCN).cuda()
 opt=T.optim.AdamW(net.parameters(),lr=rates[r],weight_decay=.01)
 phase=k[0] if len(k)==1 else 10+pairs.index(k)
 rng=np.random.default_rng(seed*10+phase)
 sc=L.T(L.amp);rows=[];err=0.
 for ep in range(1,epochs+1):
  net.train()
  idx=T.as_tensor(rng.choice(len(x),size=len(x),replace=True,p=w),device='cuda')
  for j in idx.split(256):
   val=L.loss(net,x[j],y[j],sc).mean()
   opt.zero_grad(set_to_none=True);val.backward()
   T.nn.utils.clip_grad_norm_(net.parameters(),1.)
   opt.step()
  if not vals or ep%5:continue
  net.eval()
  with T.no_grad():
   for fold,u,v,weight,count in vals:
    losses=T.cat([L.loss(net,xx,yy,sc) for xx,yy in zip(u.split(256),v.split(256))])
    rows.append([fold,ep,count,float(weight.double()@losses.double())])
   if len(k)==1:
    put(ck(k,seed,r,ep),net.state_dict())
    if r==1 and ep==20:
     old=T.load(s.old.R/f'tcn{seed}_fold{phase}.pt',map_location='cpu',weights_only=True)
     other=L.Two(L.TCN).cuda();other.load_state_dict(old['state'])
     ref=np.load(s.old.R/f'tcn{seed}.npz')['original']
     fi=np.load(path(k));ix=fi['ix'][fi['fold']==phase][:64]
     err=float(abs(other(u[:64])-L.T(ref[:,ix])).max())
     drift=float(abs(net(u[:64])-other(u[:64])).max())
     print('old replay / retraining',phase,seed,err,drift,flush=True)
     assert err<.003 and ('alternate' not in old or drift<.003),(err,drift)
 if vals:
  assert np.isfinite(rows).all()
  save(file(k,seed,r),curve=np.array(rows),error=err,drift=locals().get('drift',0.))
 return net
def search(card):
 assert (R/'ready').read_text()==digest()
 print(card,T.cuda.get_device_name(0))
 tic=time.monotonic()
 for k in sets:
  dat=None
  for seed,r in itertools.product(seeds,range(3)):
   f=file(k,seed,r)
   if f.exists():continue
   with f.with_suffix('.lock').open('a') as lk:
    try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if f.exists():continue
    if dat is None:dat=load(k)
    learn(k,seed,r,dat)
    print('complete',ident(k),seed,r,round(time.monotonic()-tic,1))
  del dat
if __name__=='__main__':
 if sys.argv[1]=='prep':prepare()
 else:search(int(sys.argv[2]))
