from fit23 import *
def main():
 a=arrays();d=dict(np.load(R/'actual.npz'));b=np.load(R/'holds.npz')
 gp=np.concatenate([q['g'] for q in (a,b,d)]);fp=np.concatenate([q['f'] for q in (a,b,d)])
 tt=np.concatenate([q['t'] for q in (a,b,d)])
 assert len(set(gp))==sum(len(set(gp[fp==z])) for z in range(3))
 assert all(tt[fp==z].max()+160<tt[fp==z+1].min() for z in (0,1))
 rows=[]
 for q,name in [(a,'main'),(a,'stream'),(d,'actual')]:
  for h in ([96] if name=='actual' else [32,96]):
   ix=np.arange(len(d['t'])) if name=='actual' else select(a,h,name=='stream')
   assert np.diff(q['t'][ix]).min()>=64+h
   for fold in [0,1,2]:
    ids=ix[q['f'][ix]==fold]
    rows.append([name,h,fold,len(ids),len(set(q['g'][ids]))])
   for jj in range(0,len(ix),512):
    ids=ix[jj:jj+512];w=q['w'][ids,:64+h];assert np.isfinite(w).all()
    def featureset(w):
     z=channels(w);z-=z[:,56:64].mean(1,keepdims=True)
     return (*features(w,z),dfeatures(w))
    ref=featureset(w)
    z=w.copy();z[:,64:,2:]+=777.
    assert all(np.array_equal(x,y) for x,y in zip(ref,featureset(z)))
    assert np.array_equal(contfeat(w),contfeat(z))
    for k in range(1,h//16):
     z=w.copy();z[:,64+16*k:]+=777.
     assert all(np.array_equal(x[:,:k],y[:,:k]) for x,y in zip(ref,featureset(z)))
    x=w.copy();x[:,:,-1]+=2
    def centered(q):
     z=channels(q);return z-z[:,56:64].mean(1,keepdims=True)
    assert abs(centered(x)-centered(w)).max()<1e-8
 for h in (32,96):
  df=pd.read_csv(D/'accuracy.csv');s=df[(df.group=='all')&(df.scheme=='main')]
  v=np.load(R/('main%d.npz'%h));w,g,f,y,X=setup(a,v['idx'],h)
  for key in ['physics','triple','power','gated']:
   yt=y[f==2,:,2:3]+y[f==2,:,3:]
   q=v[key][f==2]
   gt=meanby(abs(yt-(q[:,:,2:3]+q[:,:,3:])).mean((1,2)),g[f==2]).mean()
   assert abs(s[(s.seconds==h)&(s.model==key)].probe.item()-gt)<1e-7
  for k in ['adapt','resid']:
   assert (D/(k+str(h)+'.csv')).exists()
 z=pd.read_csv(D/'actual_support.csv')
 assert z.dynamic.sum()==len(d['t'])
 for s in [0,1]:
  report=pd.read_csv(D/('real_audit%d.csv'%s))
  assert len(report)==6 and (report['cached']+report.inferred==report.events).all()
  assert pd.read_csv(D/('audit%d.csv'%s)).hidden_leak.max()==0
  assert pd.read_csv(D/('local_audit%d.csv'%s)).prohibited_leak.max()==0
 write('verified',rows,'scheme seconds fold events groups')
 for path in D.glob('*.csv'):
  df=pd.read_csv(path);assert df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),path.name
 print('COMPLETE',len(list(D.glob('*.csv'))))
if __name__=='__main__':main()
