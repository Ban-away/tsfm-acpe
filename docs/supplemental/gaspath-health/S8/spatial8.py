"""Exploratory spatial consistency check. Reuse S8 predictions, never refit."""
from replay8 import *
def energy(v):
 r=v[...,1:]
 total=np.sum(r*r,-1,keepdims=True)
 return np.concatenate([total/8,np.maximum(total-8*r*r/7,0)/7],-1)
def sanity():
 u=np.random.default_rng(42).standard_normal((100,8))
 def toT(a):
  return np.column_stack([a.mean(1),a-a.mean(1,keepdims=True)])
 assert np.allclose(energy(toT(u)),energy(toT(u+3)))
 for i in range(8):
  e=energy(toT(u))[:,i+1]
  assert np.allclose(e,np.delete(u,i,axis=1).var(1))
  assert np.allclose(e,energy(toT(u+4*np.eye(8)[i]))[:,i+1])
def test(kind,strict=False):
 integ=sums(dT-loadpred(kind))
 cache={}
 score=np.zeros(n)
 for w in [6,36,144,288]:
  a=integ-integ[I-np.minimum(age,w)]
  fit=a[cal&(age>=w)]
  center=np.median(fit,0);std=1.4826*np.median(abs(fit-center),0)
  assert (std>0).all()
  cache[w]=(a,center,std**2)
  z=(a-center)/np.sqrt(std**2+energy(a))
  z[age<w]=0
  score=np.maximum(score,abs(triple(z)).max(1))
 if strict:
  # Lower fixed calibration budget of 1.5 events per hundred hours.
  limit=int(cal.sum()/12*1.5/100)
  j=I[cal];v=score[j];best=-1
  for candidate in np.unique(v[v>0])[::-1][:10000]:
   jj=j[v>candidate]
   cnt=0 if not len(jj) else 1+((np.diff(tm[jj])>30)|(np.diff(s[jj])!=0)).sum()
   if cnt>limit:break
   if cnt>best:best=cnt;thr=candidate
   if cnt==limit:break
 else:thr=budget(score,cal)
 rates=[]
 for m in [cal,te]:
  count=sum(rising(score[j]>thr).sum() for j in blocks(m))
  rates.append(count*1200/m.sum())
 assert rates[0]<=(1.5 if strict else 3)
 print(kind,'background',thr,rates,flush=True)
 rows=[]
 for h in ([24] if strict else [1,6,24]):
  j=trials(h);ix=np.arange(j.shape[1])
  group=s[j[:,0]]
  base=rising(score[j]>thr)[:,12:]
  for ch in range(9):
   coeff=np.zeros(9)
   if ch==0:coeff[0]=1.
   else:
    coeff[0]=.125;coeff[1:]=-.125;coeff[ch]=.875
   for amp in ([2,-2] if ch==0 else [2,-2,4,-4]):
    hits=np.zeros((*j.shape,9),bool);match=np.zeros(j.shape,bool)
    for w,(a,mu,v) in cache.items():
     profile=lambda i:np.clip((i-12)/(12*h),0,1)*amp
     u=a[j]+(profile(ix)-profile(ix-w))[:,None]*coeff
     z=(u-mu)/np.sqrt(v+energy(u))
     z[age[j]<w]=0
     H=triple(z)
     hits |= abs(H)>thr
     match |= H[:,:,ch]*np.sign(amp)>thr
    on=rising(hits.any(2))[:,12:]
    assert np.array_equal(on[:,0],base[:,0])
    for stage,l in [('end',12*h+1),('hold',12*h+13)]:
     a=on[:,:l].any(1);b=base[:,:l].any(1)
     tt=on[:,:l].argmax(1)+12
     ii=np.arange(len(j));add=a&~b; target=match[ii,tt]
     if ch:target&=hits[ii,tt,1:].sum(1)==1
     found=add&target;delay=(tt[found]-12)*5
     rr=by(found.astype(float),group)
     rows.append([kind,h,ch,amp,stage,len(a),len(rr),b.sum(),a.sum(),add.sum(),(b&~a).sum(),found.sum(),rr.mean(),np.median(delay) if len(delay) else np.nan,thr,*rates])
  print(kind,h,'done',flush=True)
 out=pd.DataFrame(rows,columns='model hours probe amp horizon trials runs background disturbed added removed correct run_rate median_delay_min thr cal100 late100'.split())
 assert len(out)==(68 if strict else 204) and (out.disturbed-out.background==out.added-out.removed).all()
 return out
if __name__=='__main__':
 sanity()
 strict='--strict' in sys.argv
 prefix='strict' if strict else 'spatial'
 for k in [arg for arg in sys.argv[1:] if arg!='--strict']:
  assert k in ['multiscale','raw','pre_branch','rand_branch']
  lock=(R/f'{prefix}_{k}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  f=D/f'{prefix}_{k}.csv'
  if f.exists():continue
  t=test(k,strict);tmp=f.with_suffix('.partial')
  t.to_csv(tmp,index=False,float_format='%.8f');tmp.replace(f)
