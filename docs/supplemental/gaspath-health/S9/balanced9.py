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
def calibrate(v,rate):
 j=I[cal];x0=v[j];limit=int(len(j)*rate/1200)
 best=-1
 for z in np.unique(x0[x0>0])[::-1][:10000]:
  p=j[x0>z]
  num=0 if not len(p) else 1+((np.diff(tm[p])>30)|(np.diff(s[p])!=0)).sum()
  if num>limit:break
  if num>best:best=num;thr=z
  if num==limit:break
 assert best>0 and thr>0
 return thr
def read(g,k,sd):
 if k not in ('stats','shortOnly'):return get(g,'direct',k,sd)
 a=np.load(R/'controls'/(key((g,'direct',k,sd))+'.npz'))
 assert np.array_equal(a['idx'],ev)
 return a['pred'].astype('d')
def make(kind,mode):
 cohort,kind=kind.split('-')
 z=np.zeros_like(T)
 if kind!='zero':
  z[ev]=np.mean([read(cohort,kind,sd)[:,[0,*range(3,11)]] for sd in [42,123,789]],axis=0)
 if mode=='common':z[:,1:]=0
 F=T-z
 cache={};level=np.zeros((n,3))
 for w in ws:
  smooth=mode in ['smooth','stable','balanced','strict'] and w>6
  valid=age>=(w+5 if smooth else w)
  u=diff(w,rolling(F) if smooth else F)
  if smooth:u[:,0]=diff(w,F)[:,0]
  fit=u[cal&valid];mu=np.median(fit,0);sig=1.4826*np.median(abs(fit-mu),0)
  assert (sig>0).all()
  if w==6:floor=sig.copy()
  if mode in ['stable','balanced','strict']:sig[1:]=floor[1:]
  e=energy(u) if mode!='plain' else 0
  z0=(u-mu)/np.sqrt(sig*sig+e)
  z0[~valid]=0
  cache[w]=(u,mu,sig*sig,smooth,valid)
  v=abs(triple(z0))
  level[:,0]=np.maximum(level[:,0],v[:,0])
  r=1 if w==6 else 2
  level[:,r]=np.maximum(level[:,r],v[:,1:].max(1))
 rate=1.5 if mode=='strict' else 3.
 group=np.array([calibrate(v,rate/3) for v in level.T]) if mode in ['balanced','strict'] else np.ones(3)
 score=(level/group).max(1)
 thr=calibrate(score,rate)
 rates=[]
 for m in [cal,te]:
  count=sum(rising(score[j]>thr).sum() for j in blocks(m))
  rates.append(count*1200/m.sum())
 assert rates[0]<=rate
 return cache,score,thr,rates,group
def gpu(a):return torch.as_tensor(a,device='cuda')
def run(kind,mode):
 cache,score,thr,rates,cut=make(kind,mode)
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
    bound=thr*gpu(np.array([cut[0]]+[cut[1 if w==6 else 2]]*8))
    pos=z>bound;neg=z< -bound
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
     rows.append([kind,mode,h,ch,amp,stage,len(a),len(rr),b.sum(),a.sum(),add.sum(),(b&~a).sum(),found.sum(),rr.mean(),np.median(delay) if len(delay) else np.nan,thr,*rates,*cut])
 out=pd.DataFrame(rows,columns='model mode hours probe amp horizon trials runs background disturbed added removed correct run_rate median_delay_min thr cal100 late100 common_weight quick_weight slow_weight'.split())
 assert len(out)==204 and (out.disturbed-out.background==out.added-out.removed).all()
 if kind=='zero' and mode=='spatial':
  base=pd.read_csv('reports/s8_codex/spatial_multiscale.csv')
  for col in ['background','disturbed','correct','added','removed','run_rate']:
   assert np.allclose(out[col],base[col],atol=1e-8),col
 return out
allmodels=['pre','rand1','rand2','rand3','raw','shortOnly','stats','zero']
methods=[('all-'+k,v) for v in ['balanced','strict'] for k in allmodels]+[('all-'+k,v) for v in ['smooth','stable'] for k in ['stats','shortOnly']]+[(g+'-'+k,'balanced') for g in ['g0','g1','g2','g3'] for k in allmodels if k!='zero']
if __name__=='__main__':
 rd=int(sys.argv[1]);guard=lock('balance'+str(rd))
 for i,(k,m) in enumerate(methods):
  if i%2!=rd:continue
  f=D/f'bal_{k}_{m}.csv'
  if f.exists():continue
  t=run(k,m)
  tmp=f.with_suffix('.partial')
  t.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(f)
 print('COMPLETE',rd)
