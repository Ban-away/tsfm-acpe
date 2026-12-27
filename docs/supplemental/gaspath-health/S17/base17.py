from base16 import *
S16=Path('runs/s16_codex')
D=Path('reports/s17_codex'); R=Path('runs/s17_codex')
def save(name,data,cols):
 df=pd.DataFrame(data,columns=cols.split())
 assert df.notna().all().all() and len(df)>0
 f=D/(name+'.csv');tmp=f.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(f)
def guard(name):
 f=(R/(name+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def calibration(a,frac,rate,j=jc):
 mu=np.median(a[j],0);scale=1.4826*np.median(abs(a[j]-mu),0)
 assert np.min(scale)>0
 strength=abs(triple((a-mu)/scale)).max(1);r=strength[j]
 top=np.sort(r)[::-1]
 for k in range(int(len(j)*frac),-1,-1):
  cut=top[k]
  if events(j[r>cut])*1200<=len(j)*rate:break
 assert cut>0
 return mu,scale*cut,strength>cut
def gradient():
 with np.load(S16/'none.npz') as z:
  a=np.zeros((n,2,8));a[z['idx']]=z['bg24'][:,1:]
 floor=np.median(a[jc,1],0)
 return a[:,0]/np.hypot(a[:,1],floor),floor
def eventrate(mask,j):return events(j[mask[j]])*1200/len(j)
def splitmetrics(alarm):
 assert alarm[jc].mean()<=.01 and eventrate(alarm,jc)<=3+1.e-9
 return [eventrate(alarm,jc),alarm[jc].mean(),eventrate(alarm,jt),alarm[jt].mean(),by(alarm[jt],s[jt]).mean()]
def rate(a):return (avg@a.astype(float)).mean()
def model(k,mode,sdset=(42,123,789)):
 raw=errors('uncorrected');a=[]
 if mode=='original':return direct(k)
 for sd in sdset:
  f=Path('runs/s9_codex/three')/f'all_direct_{k}_{sd}.npz' if mode=='readout' else R/f'{k}_{sd}_{mode}.npz'
  with np.load(f) as z:
   assert np.array_equal(z['idx'],ev)
   a.append(z['pred'][:,:1].astype(float))
 raw[ev]-=np.mean(a,0)
 return raw
def change(k,mode):
 b=np.zeros((n,8));b[11:]=smooth(model(k,mode))
 return b-np.roll(b,288,0)
def criterion(d):
 return calibration(component(d),.005,1.5)
def drift_scores():
 z,floor=gradient()
 with np.load(S16/'none.npz') as f:
  v={a:f[f'new24_{a}'] for a in [2,4]}
 return z,{a:u[...,1,:]/np.hypot(u[...,2,:],floor) for a,u in v.items()}
def clean_group(v):return (avg@v).mean(1)
