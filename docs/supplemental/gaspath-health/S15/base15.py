from common9 import *
from replay8 import blocks,triple
from scipy.signal import lfilter
D=Path('reports/s15_codex'); R=Path('runs/s15_codex')
def save15(name,data,cols):
 df=pd.DataFrame(data,columns=cols.split())
 assert df.notna().all().all()
 f=D/(name+'.csv');tmp=f.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.8f');tmp.replace(f)
def read15(k,key='pred'):
 with np.load(R/(k+'.npz')) as z:
  assert np.array_equal(z['idx'],ev)
  return z[key]
def errors(k):
 a=y[q,:1]+y[q,3:]
 if k=='direct9':
  pred=[]
  for sd in [42,123,789]:
   with np.load(f'runs/s9_codex/three/all_direct_pre_{sd}.npz') as z:
    assert np.array_equal(ev,z['idx'])
    v=z['pred'].astype(float);pred.append(v[:,:1]+v[:,3:])
  a[ev]-=np.mean(pred,0)
 elif k!='uncorrected':a[ev]-=read15(k)
 return a
def center(z):
 m=np.median(z,axis=-1,keepdims=True)
 return np.concatenate([m,z-m],-1)
def smooth(z):
 return np.lib.stride_tricks.sliding_window_view(z,12,axis=0).mean(-1)
alpha=1-2**(-1/72)
def ema_before(z):
 return lfilter([0.,alpha],[1.,alpha-1],z,axis=0)
def residuals(a):
 b=np.zeros_like(a);b[11:]=smooth(a)
 init=np.zeros_like(a);ema=np.zeros_like(a)
 for g in blocks(te)+blocks(cal):
  if len(g)<24:continue
  init[g]=a[g[:24]].mean(0)
  t=g[24:];ema[t]=ema_before(a[t]-init[t]) if len(t) else 0
 return b,init,ema
def ref(mode,b,h,e,i):
 if mode=='population':return 0.
 if mode=='initial':return h[i]
 if mode=='ema':return h[i]+e[i]
 if mode=='bounded':return h[i]+e[i].clip(-.5,.5)
 return b[i-int(mode[3:])*12]
def events(j):
 return int(len(j)>0)+int(np.sum((np.diff(tm[j])>30)|(np.diff(s[j])!=0)))
minimum=24+576+13
valid=age>=minimum
jc=I[cal&valid];jt=I[te&valid]
ids=np.concatenate([g[minimum::590] for g in blocks(te) if len(g)>minimum])
assert (s[ids]==s[ids-589]).all() and (np.diff(ids)>=590).all()
def calibrate(v):
 # At most 1% occupied, at most 3 episodes/100 h. Increase threshold if needed.
 r=v[jc];z=np.sort(r)[::-1]
 for k in range(len(jc)//100,-1,-1):
  cut=z[k]
  if events(jc[r>cut])*1200<=3*len(jc):return cut
 raise ValueError()
modes=['population','initial','lag24','lag48','ema','bounded']
allk=['physical','raw','pre','rand1','rand2','rand3']
if __name__=='__main__':
 near=np.zeros(n);near[ev]=read15('support','near')
 above=x[q,1]>x[q[fit],1].max()
 rows=[]
 for kind in allk:
  a=errors(kind);c=a.mean(1);local=np.abs(a-c[:,None]).mean(1)
  for part,m in [('cal',cal),('late',te),('long',valid&te)]:
   for label,t in [('all',m),('near',m&(near<=1)),('far',m&(near>1)),('above',m&above)]:
    if t.sum()<12:continue
    rows.append([kind,part,label,t.sum(),len(set(s[t])),t.sum()/m.sum(),abs(c[t]).mean(),local[t].mean(),abs(a[t]).mean(),by(abs(a[t]),s[t]).mean(),abs(by(c[t],s[t])).mean()])
 save15('transfer',rows,'model period region points runs share common local probe run_probe run_abs_bias')
 print('effective',len(jc),len(jt),len(ids),len(set(s[ids])))
