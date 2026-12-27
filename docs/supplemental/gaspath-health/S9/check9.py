from train9 import *
from control9 import summary,setting,out
torch.set_num_threads(1)
assert {f.stem for f in out.glob('*.npz')}==set(map(key,setting()))
short,seq=inputs()
stat=summary()
sub=np.linspace(0,len(ev)-1,103,dtype=int)
vec={k:emb(i)[ev[sub]] for i,k in enumerate(['pre','rand1','rand2','rand3'])}
errs=[];records=[];limits=[]
for g,m in groups.items():
 S=scaled(short,m)[ev[sub]]
 vec['stats']=scaled(stat,m)[ev[sub]]
 vec['raw']=scaled(seq,m)[ev[sub]]
 vec['shortOnly']=np.zeros_like(vec['stats'])
 for label,mask in [('cal',cal),('late',te)]:
  for i,name in enumerate(['command','power','inlet','proxy','gap']):
   v=short[:,i]
   limits.append([g,label,name,np.mean(v[mask]<v[m].min()),np.mean(v[mask]>v[m].max()),np.mean(abs(v[mask]-v[m].mean())>3*v[m].std())])
 for job in list(jobs())+list(setting()):
  if job[0]!=g:continue
  _,stage,k,sd=job
  path=(out if k in ['stats','shortOnly'] else R)/key(job)
  ck=torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)
  z=np.load(path.with_suffix('.npz'))
  assert np.array_equal(z['idx'],ev) and ck['job']==key(job) and ck['sig']==z['sig'].item()
  net=Net(k);net.load_state_dict(ck['net'])
  with torch.no_grad():u=net(torch.tensor(S),torch.tensor(vec[k])).numpy()*ck['scale']
  v=z['pred'].astype('d')
  assert np.isfinite(v).all() and np.allclose(v[sub],u,rtol=3e-5,atol=.0005)
  errs.append(abs(v[sub]-u).max())
  if k not in ['stats','shortOnly']:continue
  for w in ([1] if stage=='short' else ws):
   for label,mask in [('cal',cal),('late',te)]:
    j=I[mask] if stage=='short' else I[mask&(age>=w)]
    a=np.searchsorted(ev,j)
    delta=v[a] if stage=='short' else v[a]-v[a-w]
    error=abs((y[q[j]]-y[q[j]-5*w])-delta)
    _,ix,cnt=np.unique(s[j],return_inverse=True,return_counts=True)
    t=(1/cnt[ix]/len(cnt))@error
    records.append([g,w*5,label,k,sd,*t[:3],t[3:].mean()])
print(len(errs),'models checked, max diff',max(errs))
pd.DataFrame(limits,columns='cohort period variable below above outside3sd'.split()).to_csv(D/'coverage.csv',index=False,float_format='%.7f')
p=pd.DataFrame(records,columns='cohort minutes phase model seed common speed pressure local'.split())
p.to_csv(D/'controls.csv',index=False,float_format='%.9f')
