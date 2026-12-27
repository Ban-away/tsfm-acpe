"""S9 direct response and spatial replay. All references follow the observed stream."""
from review9 import *
sys.path.insert(0,str(Path('reports/s8_codex').resolve()))
from replay8 import triple,blocks,budget,trials,rising
from spatial8 import energy
T=y[q][:,[0,*range(3,11)]]
def diff(w,F):
 return F-F[I-np.minimum(age,w)]
def rolling(a):
 # trailing 6 endpoints, only used for age>=5
 out=a.copy()
 for r in range(1,6):out+=np.roll(a,r,axis=0)
 return out/6
def make(kind,mode):
 z=np.zeros_like(T)
 if kind!='zero':
  z[ev]=np.mean([get('all','direct',kind,sd)[:,[0,*range(3,11)]] for sd in [42,123,789]],axis=0)
 if mode=='common':z[:,1:]=0
 F=T-z
 cache={};score=np.zeros(n);level=[]
 for w in ws:
  smooth=mode in ['smooth','stable'] and w>6
  valid=age>=(w+5 if smooth else w)
  u=diff(w,rolling(F) if smooth else F)
  if smooth:u[:,0]=diff(w,F)[:,0]
  fit=u[cal&valid];mu=np.median(fit,0);sig=1.4826*np.median(abs(fit-mu),0)
  assert (sig>0).all()
  if w==6:floor=sig.copy()
  if mode=='stable':sig[1:]=floor[1:]
  e=energy(u) if mode!='plain' else 0
  z0=(u-mu)/np.sqrt(sig*sig+e)
  z0[~valid]=0
  cache[w]=(u,mu,sig*sig,smooth,valid)
  score=np.maximum(score,abs(triple(z0)).max(1))
 thr=budget(score,cal)
 rates=[]
 for m in [cal,te]:
  count=sum(rising(score[j]>thr).sum() for j in blocks(m))
  rates.append(count*1200/m.sum())
 assert rates[0]<=3
 return cache,score,thr,rates
def gpu(a):return torch.as_tensor(a,device='cuda')
def run(kind,mode):
 cache,score,thr,rates=make(kind,mode)
 print(kind,mode,thr,rates,flush=True)
 cond=[(ch,amp) for ch in range(9) for amp in ([2,-2] if ch==0 else [2,-2,4,-4])]
 rows=[]
 for h in [1,6,24]:
  j=trials(h);ix=np.arange(j.shape[1])
  group=s[j[:,0]]
  base=rising(score[j]>thr)[:,12:]
  for start in range(0,len(cond),4):
   batch=cond[start:start+4]
   coeff=np.zeros((len(batch),9))
   for i,(ch,amp) in enumerate(batch):
    if ch==0:coeff[i,0]=amp
    else:
     coeff[i,0]=amp/8;coeff[i,1:]=-amp/8;coeff[i,ch]=amp*7/8
   hits=torch.zeros((len(batch),*j.shape,9),device='cuda',dtype=torch.bool)
   match=torch.zeros(hits.shape[:-1],device='cuda',dtype=torch.bool)
   for w,(u,mu,var,smooth,valid) in cache.items():
    profile=lambda i:np.clip((i-12)/(12*h),0,1)
    pert=lambda t:profile(t)-profile(t-w)
    dd=pert(ix)[None,:,None]*coeff[:,None,:]
    if smooth:dd[:,:,1:]=np.mean([pert(ix-k) for k in range(6)],0)[None,:,None]*coeff[:,None,1:]
    a=gpu(u[j])[None]+gpu(dd)[:,None]
    if mode=='plain':den=gpu(np.sqrt(var))
    else:
     sq=a[...,1:].square();total=sq.sum(-1,keepdim=True)
     e=torch.cat([total/8,(total-8*sq/7).clamp_min(0)/7],-1)
     den=(e+gpu(var)).sqrt()
    z=(a-gpu(mu))/den
    z.masked_fill_(gpu(~valid[j])[None,:,:,None],0)
    pos=z>thr;neg=z< -thr
    v=pos[:,:,2:]&pos[:,:,1:-1]&pos[:,:,:-2]
    b=neg[:,:,2:]&neg[:,:,1:-1]&neg[:,:,:-2]
    hits[:,:,2:] |= (v|b)
    for i,(ch,amp) in enumerate(batch):match[i,:,2:] |= (v if amp>0 else b)[i,:,:,ch]
   alarms=hits.any(-1).cpu().numpy()
   single=(hits[:,:,:,1:].sum(-1)==1).cpu().numpy()
   good=match.cpu().numpy()
   for i,(ch,amp) in enumerate(batch):
    on=rising(alarms[i])[:,12:]
    assert np.array_equal(on[:,0],base[:,0])
    for stage,l in [('end',12*h+1),('hold',12*h+13)]:
     a=on[:,:l].any(1);b=base[:,:l].any(1)
     tt=on[:,:l].argmax(1)+12
     ii=np.arange(len(j));add=a&~b; target=good[i,ii,tt]
     if ch:target&=single[i,ii,tt]
     found=add&target;delay=(tt[found]-12)*5
     rr=by(found.astype(float),group)
     rows.append([kind,mode,h,ch,amp,stage,len(a),len(rr),b.sum(),a.sum(),add.sum(),(b&~a).sum(),found.sum(),rr.mean(),np.median(delay) if len(delay) else np.nan,thr,*rates])
 out=pd.DataFrame(rows,columns='model mode hours probe amp horizon trials runs background disturbed added removed correct run_rate median_delay_min thr cal100 late100'.split())
 assert len(out)==204 and (out.disturbed-out.background==out.added-out.removed).all()
 if kind=='zero' and mode=='spatial':
  base=pd.read_csv('reports/s8_codex/spatial_multiscale.csv')
  for col in ['background','disturbed','correct','added','removed','run_rate']:
   assert np.allclose(out[col],base[col],atol=1e-8),col
 return out
methods=[('zero','spatial')]+[(k,v) for v in ['plain','spatial','common','smooth','stable'] for k in ['pre','raw','rand1','rand2','rand3']]+[('zero','smooth'),('zero','stable')]
if __name__=='__main__':
 rd=int(sys.argv[1]);guard=lock('play'+str(rd))
 for i,(k,m) in enumerate(methods):
  if i%2!=rd:continue
  f=D/f'play_{k}_{m}.csv'
  if f.exists():continue
  t=run(k,m)
  tmp=f.with_suffix('.partial')
  t.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(f)
 print('COMPLETE',rd)
