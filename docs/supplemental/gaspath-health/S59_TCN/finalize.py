"""Use only in-fold validation curves to select each outer model. Freeze before late scoring."""
from fast import *
from fit46 import solve
def choose():
 assert (R/'ready').read_text()==digest()
 rows=[];checks=[]
 for k,seed,r in itertools.product(sets,seeds,range(3)):
  with np.load(file(k,seed,r)) as a:
   assert a['curve'].shape==(16*len(k),4)
   for j,ep,n,val in a['curve']:
    assert int(j) in k
    outer=next((v for v in k if v!=j),4)
    rows.append([outer,int(j),seed,r,rates[r],int(ep),int(n),val])
   if len(k)==1 and r==1:
    checks.append([k[0],seed,float(a['error']),float(a['drift'])])
 df=pd.DataFrame(rows,columns='outer valid seed rate_id lr epoch segments loss'.split())
 assert len(df)==2304 and not df.duplicated(['outer','valid','seed','rate_id','epoch']).any()
 write('validation',df)
 write('replay',pd.DataFrame(checks,columns='outer seed checkpoint_error retrain_difference'.split()))
 choices=[]
 for outer in range(5):
  opt=[]
  for (r,e),z in df[df.outer==outer].groupby(['rate_id','epoch']):
   assert set(z.valid)==set(range(4))-{outer}
   assert len(z.seed.unique())==3
   opt.append((np.average(z.loss,weights=z.segments),e,r))
  assert len(opt)==48
  best,ep,r=min(opt)
  old=next(q[0] for q in opt if q[1:]==(20,1))
  choices.append([outer,r,rates[r],ep,best,old,1-best/old])
 table=pd.DataFrame(choices,columns='outer rate_id lr epoch selected_loss reference_loss reduction'.split())
 print(table)
 write('choices',table)
 (R/'chosen').write_text(s.old.sig(D/'validation.csv',D/'choices.csv',R/'ready',D/'finalize.py'))
def select(k):
 assert (R/'chosen').read_text()==s.old.sig(D/'validation.csv',D/'choices.csv',R/'ready',D/'finalize.py')
 row=pd.read_csv(D/'choices.csv').iloc[k]
 return int(row.rate_id),int(row.epoch)
def predict(net,h):
 net.eval()
 out=L.predict(net,h)
 org=L.Two(native).cuda().eval()
 org.load_state_dict(net.state_dict())
 j=s.sample13(len(h))
 err=abs(L.predict(org,h[j])-out[:,j]).max()
 assert err<.003 and np.isfinite(out).all(),err
 return out,float(err)
def key(seed):return 'tcn'+str(seed)
def fit(card):
 a=s.fitted_data()
 g=a['g'];m=np.ones(len(g),bool)
 assert len(g)==8719
 for seed in seeds[card::2]:
  dest=R/f'model{seed}.pt'
  if dest.exists():
   assert T.load(dest,map_location='cpu',weights_only=True)['source']==(R/'chosen').read_text()
   continue
  seen=np.zeros(len(g));net=np.empty((2,len(g),30,3),'f')
  err=0.
  for k in range(4):
   r,ep=select(k);ix=np.flatnonzero(a['fold']==k)
   with np.load(path((k,))) as data:
    assert np.array_equal(data['ix'],a['fit']) and np.array_equal(data['fold'],a['fold'])
    assert np.array_equal(data['x'][ix],a['h'][ix])
    assert not set(g[ix])&set(g[data['tr']])
   model=L.Two(L.TCN).cuda()
   model.load_state_dict(T.load(ck((k,),seed,r,ep),weights_only=True,map_location='cpu'))
   pred,diff=predict(model,a['h'][ix]);net[:,ix]=pred
   err=max(err,diff);seen[ix]+=1
  assert (seen==1).all()
  beta=[];delta=0.
  for j,b in enumerate((3.,1.,.15)):
   A,X=s.design(a,net,j,key(seed))
   out,q=solve(A,X,a['y'][:,:,j],g,m,b)
   delta=max(delta,abs(s.predict(A,X,q)-out).max())
   beta.append(q)
  assert delta<1e-8
  r,ep=select(4)
  if (r,ep)==(1,20):
   state=T.load(s.old.R/f'tcn{seed}_fold4.pt',weights_only=True,map_location='cpu')['state']
  else:
   d=np.load('runs/s46_codex/episodes.npz')
   i=a['fit'];assert np.array_equal(i,np.flatnonzero(d['p']==0))
   y=(d['x'][i,320:,1:]-d['driver'][i,320:]).reshape(-1,30,16,3).mean(2)
   state=learn((4,),seed,r,(L.T(a['h']),L.T(y),L.weights(g),[]),ep).state_dict()
  put(dest,dict(state=state,beta=T.tensor(np.stack(beta)),err=float(err),delta=float(delta),source=(R/'chosen').read_text()))
  print('fit',seed,err,delta)
def get(seed):
 obj=T.load(R/f'model{seed}.pt',map_location='cpu',weights_only=True)
 assert obj['source']==(R/'chosen').read_text() and obj['beta'].shape==(3,30,64)
 return obj
def signature():
 return s.old.sig(R/'chosen',*(R/f'model{seed}.pt' for seed in seeds),s.R/'frozen.npz')
def seal():
 rows=[]
 for seed in seeds:
  a=get(seed);rows.append([seed,a['err'],a['delta']])
 write('fit',pd.DataFrame(rows,columns='seed native_error readout_error'.split()))
 (R/'sealed').write_text(signature())
def late(card):
 assert (R/'sealed').read_text()==signature()
 tag=s.tags[card];d=s.old.sample(tag);i=s.select(d,tag)
 a=s.eval_data(d,i)
 rows=[]
 for seed in seeds:
  obj=get(seed)
  net=L.Two(L.TCN).cuda();net.load_state_dict(obj['state'])
  out,err=predict(net,a['h'])
  rows.append([tag,seed,len(i),err])
  save(R/f'{tag}_{seed}.npz',out=out,ix=i,signature=signature())
 write('late'+str(card),pd.DataFrame(rows,columns='clock seed windows native_error'.split()))
if __name__=='__main__':
 enable()
 mode=sys.argv[1]
 if mode=='select':choose()
 elif mode=='seal':seal()
 else:globals()[mode](int(sys.argv[2]))
