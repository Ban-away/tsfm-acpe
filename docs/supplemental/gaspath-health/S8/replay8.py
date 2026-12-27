"""S8 replay. Always use completed prediction files. No simulated values enter fitted models."""
from common5 import *
import fcntl, hashlib
D=Path('reports/s8_codex'); R=Path('runs/s8_codex')
c=np.load(O/'selected.npz')['cuts']
cal=(first>=c[1])&(last<c[2]);te=first>=c[2]
seq=I[cal|te]
T=y[q][:,[0,*range(3,11)]]
dT=T-y[q-5][:,[0,*range(3,11)]]
def blocks(mask):
 j=I[mask]
 return np.split(j,np.where((np.diff(s[j])!=0)|(np.diff(tm[j])!=5))[0]+1)
def sums(data):
 # Build full causal histories, not just the injected portion.
 out=np.zeros_like(data)
 for seg in blocks(cal)+blocks(te):
  out[seg]=np.cumsum(data[seg],axis=0)
 return out
def elapsed(mask):
 ix=np.zeros(n,int)
 for seg in blocks(mask):ix[seg]=np.arange(len(seg))
 return ix
age=elapsed(cal)+elapsed(te)
def triple(v):
 # v is [points,channels] or [trials,points,channels]
 d=np.lib.stride_tricks.sliding_window_view(v,3,axis=-2)
 out=np.zeros_like(v)
 out[...,2:,:]=np.maximum(d.min(-1),0)+np.minimum(d.max(-1),0)
 return out
def rising(alarm):
 p=np.pad(alarm,[(0,0)]*(alarm.ndim-1)+[(6,0)])
 return alarm & ~np.lib.stride_tricks.sliding_window_view(p,7,axis=-1)[...,:6].any(-1)
def budget(strength,mask):
 j=I[mask];v=strength[j]
 u=np.unique(v[v>0])[::-1];limit=int(len(v)/12*3/100)
 # Descending thresholds, return first crossing of budget from conservative side.
 def count(t):
  jj=j[v>t]
  if not len(jj):return 0
  return int(1+((np.diff(tm[jj])>30)|(np.diff(s[jj])!=0)).sum())
 best=(0,u[0])
 for threshold in u[:min(len(u),10000)]:
  k=count(threshold)
  if k>limit:break
  if k>=best[0]:best=k,threshold
  if k==limit:break
 return best[1]
def trials(h):
 l=12*(h+2)+1
 return np.stack([seg[i:i+l] for seg in blocks(te) for i in range(0,len(seg)-l+1,l)])
def loadpred(kind):
 if kind=='lag' or kind=='multiscale':return np.zeros_like(dT)
 out=np.zeros_like(dT)
 seeds=[0] if kind=='ridge' else [42,123,789]
 for seed in seeds:
  m=np.load(R/f'full_{kind}_{seed}.npz')
  assert np.array_equal(m['idx'],seq)
  out[seq]+=m['pred'][:,[0,*range(3,11)]]/len(seeds)
 return out
def run(kind):
 windows=[6] if kind=='lag' else [6,36,144,288]
 pred=loadpred(kind)
 # Difference over a window is the sum of its five-minute innovations.
 # Cursor at a segment's first q is the first available history anchor.
 integ=sums(dT-pred)
 def raw(w):
  diff=integ-integ[I-np.minimum(age,w)]
  fit=diff[cal&(age>=w)]
  center=np.median(fit,0);std=1.4826*np.median(abs(fit-center),0)
  assert (std>0).all()
  z=(diff-center)/std
  z[age<w]=0
  return z,std
 cache={w:raw(w) for w in windows}
 # Calibration and background on the unbroken stream, per-window same sign vote.
 V=np.maximum.reduce([abs(triple(cache[w][0])) for w in windows])
 strength=V.max(1);thr=budget(strength,cal)
 bg=[]
 for period,mask in [('cal',cal),('late',te)]:
  runs=blocks(mask)
  e=sum(rising(strength[j]>thr).sum() for j in runs)
  if period=='cal':assert e<=int(mask.sum()/12*3/100)
  bg.append([kind,period,thr,int(mask.sum()),e,e*1200/mask.sum(),*[np.mean(age[mask]>=w) if w in windows else 0 for w in (6,36,144,288)]])
 save=[]
 for h in [1,6,24]:
  j=trials(h);l=j.shape[1]; ix=np.arange(l)
  # Prefix precedes injection, restore six prior triggers when merging events.
  assert (np.diff(tm[j],axis=1)==5).all()
  bgflags=strength[j]>thr
  bg_on=rising(bgflags)[:,12:]
  good=np.arange(len(j))
  for ch in range(9):
   coeff=np.zeros(9)
   if ch==0:coeff[0]=1.
   else:
    coeff[0]=.125;coeff[1:]=-.125;coeff[ch]=.875
   for amp in ([2,-2] if ch==0 else [2,-2,4,-4]):
    # Response-free inputs keep model predictions fixed. Change enters both
    # current measurement and every retained reference after its arrival.
    hits=np.zeros((*j.shape,9),bool);match=np.zeros(j.shape,bool)
    for w in windows:
     z,sd=cache[w]
     profile=lambda i:np.clip((i-12)/(12*h),0,1)*amp
     perturb=(profile(ix)-profile(ix-w))[:,None]*coeff/sd
     v=z[j]+perturb
     v[age[j]<w]=0
     H=triple(v)
     hits |= abs(H)>thr
     match |= H[:,:,ch]*np.sign(amp)>thr
    # First two points cannot affect a new event after the 12-point warmup.
    on=rising(hits.any(2))[:,12:]
    for stage,length in [('end',12*h+1),('hold',12*h+13)]:
     a=on[:,:length].any(1);b=bg_on[:,:length].any(1)
     tt=on[:,:length].argmax(1)+12
     add=a&~b; target=match[good,tt]
     if ch:target&=hits[good,tt,1:].sum(1)==1
     found=add&target;delay=(tt[found]-12)*5
     group=s[j[:,0]]
     rates=by(found.astype(float),group)
     save.append([kind,h,ch,amp,stage,len(a),len(rates),b.sum(),a.sum(),add.sum(),(b&~a).sum(),found.sum(),rates.mean(),np.median(delay) if len(delay) else np.nan])
 return bg,save
if __name__=='__main__':
 if '--check' in sys.argv:
  for h,nt in [(1,2946),(6,1109),(24,334)]:
   j=trials(h)
   assert len(j)==nt and len(np.unique(j))==j.size and (np.diff(tm[j],axis=1)==5).all()
  assert np.array_equal(rising(np.array([1,0,1,0,0,0,0,0,0,1],bool)),[1,0,0,0,0,0,0,0,0,1])
  print('trial indexing OK');quit()
 kind=sys.argv[1]
 assert kind in ['lag','multiscale','ridge','raw','pre_branch','rand_branch','pre_shared']
 lock=(R/f'{kind}_replay.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 bgf=D/f'bg_{kind}.csv';dest=D/f'slow_{kind}.csv'
 sig=hashlib.sha256(Path(__file__).read_bytes()+kind.encode()+c.tobytes()+s.tobytes()+T.tobytes()+loadpred(kind).tobytes()).hexdigest()
 mark=R/f'{kind}_replay.ok'
 if mark.exists():
  assert mark.read_text()==sig and bgf.exists() and dest.exists()
  quit()
 bg,hits=run(kind)
 for p,rows,cols in [(bgf,bg,'model period threshold pts events per100h valid30m valid3h valid12h valid24h'),(dest,hits,'model hours probe amp horizon trials runs background disturbed added removed correct run_rate median_delay_min')]:
  tmp=p.with_suffix('.partial')
  pd.DataFrame(rows,columns=cols.split()).to_csv(tmp,index=False,float_format='%.8f')
  tmp.replace(p)
 mark.write_text(sig)
 print('DONE',kind,bg)
