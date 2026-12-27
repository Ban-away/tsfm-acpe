from base15 import *
D=Path('reports/s16_codex'); R=Path('runs/s16_codex')
def save(name,data,cols):
 df=pd.DataFrame(data,columns=cols.split())
 assert df.notna().all().all() and len(df)>0
 f=D/(name+'.csv');tmp=f.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(f)
def guard(name):
 f=(R/(name+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def direct(k):
 if k=='none':return errors('uncorrected')
 a=[]
 for sd in [42,123,789]:
  with np.load(f'runs/s9_codex/three/all_direct_{k}_{sd}.npz') as z:
   assert np.array_equal(ev,z['idx'])
   p=z['pred'].astype(float);a.append(p[:,:1]+p[:,3:])
 w=errors('uncorrected');w[ev]-=np.mean(a,0)
 return w
def hourly(k):
 a=direct(k);b=np.zeros_like(a);b[11:]=smooth(a)
 return b
def budget(a):
 z=np.sort(a[jc])[::-1]
 for k in range(len(jc)//200,-1,-1):
  cut=z[k]
  if events(jc[a[jc]>cut])*1200<=len(jc)*1.5:return cut
 raise ValueError()
def norm(z):
 mu=np.median(z[jc],0);sig=1.4826*np.median(abs(z[jc]-mu),0)
 assert (sig>0).all()
 f=abs(triple((z-mu)/sig)).max(1)
 cut=budget(f)
 return mu,sig*cut,f>cut
def common():
 b=hourly('pre');d=b-np.roll(b,288,0)
 mu,w,alarm=norm(np.median(d,axis=1,keepdims=True))
 return d,mu,w,alarm
ix=ids[:,None]+np.arange(-2,1);group=s[ids];gs=np.unique(group)
avg=np.stack([(group==j)/np.sum(group==j) for j in gs])
ch=np.arange(9).repeat(2);sign=np.array([1,-1]*9)
vec=np.vstack([np.ones(8),np.eye(8)])[ch]*sign[:,None]
shapes=['new','half','plateau','sigmoid','fast','step']
def curve(label):
 t=np.arange(-589,1)
 v=np.clip(1+t/288,0,1);a=np.clip((t+576)/275,0,1)
 return dict(new=v,half=.5*(v+a),plateau=a,sigmoid=v*v*(3-2*v),fast=np.clip(2*v-1,0,1),step=(t>=-144)*1.)[label]
def inject(label,h):
 z=smooth(curve(label))
 return z[np.arange(-3,0)[:,None]-np.arange(h,-1,-1)*12]
def component(z):
 return np.median(z,axis=-1,keepdims=True)
def asflags(z):
 return (z>1).all(2).astype(int)-(z< -1).all(2).astype(int)
def check():
 assert (s[ids]==s[ids-589]).all() and len(ids)==169 and len(gs)==26
 assert all(not set(s[a])&set(s[b]) for a,b in [(fit,cal),(fit,te),(cal,te)])
 assert np.all(np.diff(ids)>=590)
 assert all((s[j]==s[j-589]).all() for j in [jc,jt])
 assert (age[jc]>=613).all() and (age[jt]>=613).all()
check()
