from rank20 import *
def anchors(a,h):
 z=h[:,-30:].mean(1)
 out=[];counts=[];byage=[]
 for g in np.unique(a[a[:,3]>0,0]):
  ids=np.flatnonzero(a[:,0]==g)
  age=a[ids,4]-a[ids,1]
  day=ids[age<1440]
  for j in ids[age>=1440+63]:
   lag=a[j,4]-a[ids,4]
   ok=(distance(z,ids,j)<=1).all(1)
   initial=ids[(age<1440)&ok]
   earlier=ids[(lag>=1440)&ok]
   if not len(initial):continue
   def closest(v):return v[np.argmin((distance(z,v,j)**2).sum(1))]
   base=closest(initial)
   adj=ids[(lag>=1440)&(lag<=1440+120)]
   out.append([j,base,closest(earlier) if len(earlier) else -1,earlier[-1] if len(earlier) else -1,adj[-1] if len(adj) else -1])
 return np.array(out)
def response(T,j,sources,flag):
 # flag marks windows affected before forming the 30-minute averages.
 # For crossing the onset the affected minute fraction is used, including earlier anchors.
 true=np.c_[T.mean(1),loc(T)];Y=true[j]
 base={k:Y-np.median(true[ix],1) for k,ix in sources.items()}
 for amp in [2,4,8]:
  for sign in [-1,1]:
   for c in range(-1,8):
    u=T.copy()
    if c<0:u+=sign*amp*flag[:,None]
    else:u[:,c]+=sign*amp*flag
    l=np.c_[u.mean(1),loc(u)]
    for k,ix in sources.items():
     trial=l[j]-np.median((true if k=='across' else l)[ix],1)
     yield k,amp,sign,c,base[k],trial
def evaluate(a,T,j,src,tag,full=False):
 age=a[:,4]-a[:,1]
 flag=np.ones(len(a)) if full else np.clip((age-1440+1)/30,0,1)
 assert (flag[j]==1).all()
 cal=a[j,3]==1;te=a[j,3]==2
 assert cal.sum() and te.sum()
 g=a[j,0]
 for k,ix in src.items():
  assert (a[ix,4]+64<=a[j,None,4]).all()
  if k=='first':assert (age[ix]<1440).all()
  if k not in ('across','first'):assert (a[ix,4]+1440<=a[j,None,4]).all()
 print(tag,len(j),cal.sum(),te.sum(),flush=True)
 subsets={'all':te,'first_query':te&(np.r_[True,np.diff(g)!=0]),'24to72':te&(age[j]>=2880)&(age[j]<5760),'after72':te&(age[j]>=5760)}
 res={};cut={};bg=[];power=[]
 for k,amp,sign,c,y,z in response(T,j,src,flag):
  branch='common' if c<0 else 'local'
  obs=abs(y[:,0]) if c<0 else abs(y[:,1:]).max(1)
  if (k,branch) not in cut:
   h=np.quantile(obs[cal],.95,method='higher');cut[k,branch]=h
   for group,b in subsets.items():
    if b.any():
     mae=abs(y[b,0]) if c<0 else abs(y[b,1:]).mean(1)
     bg.append([tag,k,branch,group,cal.sum(),len(set(g[cal])),b.sum(),len(set(g[b])),h,by(obs[b]>h,g[b]).mean(),by(mae,g[b]).mean()])
  h=cut[k,branch]
  hit=(obs<=h)&(sign*z[:,c+1]>h)
  if c>=0:hit&=(abs(z[:,1:])>h).sum(1)==1
  rate=(z[:,c+1]-y[:,c+1])/(sign*amp)
  assert rate.min()>-1e-8 and rate.max()<1+1e-8
  if k=='across':assert np.max(abs(rate-1))<1e-8
  if full and k!='across':assert np.max(abs(rate))<1e-8
  res.setdefault((k,branch,amp),[]).append(np.c_[hit,rate])
 for (k,b,amp),rows in res.items():
  x=np.mean(rows,0)
  for group,m in subsets.items():
   if m.any():
    u=by(x[m],g[m])
    power.append([tag,k,b,amp,group,m.sum(),len(u),*u.mean(0)])
 return bg,power
def main():
 lock=guard('within')
 a,h,T=load()
 data=anchors(a,h);j,u,v,w,x=data.T
 full=np.flatnonzero((a[:,3]>0)&(a[:,4]-a[:,1]>=1503))
 sel=np.load(R/'selected.npz')['physical'][:,0]
 jj,_,_=get()
 idx=np.full(len(a),-1);idx[jj]=np.arange(len(jj))
 mask=(idx[j]>=0)&(v>=0)
 coverage=[];bg=[];power=[]
 for phase in [1,2]:
  for name,k in [('original',np.flatnonzero(a[:,3]==phase)),('time',full),('firstday',j),('paired',j[mask]),('daylag',j[mask&(x>=0)])]:
   k=k[a[k,3]==phase];coverage.append([phase,name,len(k),len(set(a[k,0]))])
 write('within_support',coverage,'period selection windows segments')
 for label,b in [('paired',mask),('daylag',mask&(x>=0)),('firstday',j>=0)]:
  src={'first':u[b,None]}
  if label!='firstday':
   src.update(closest=v[b,None],recent=w[b,None],across=sel[idx[j[b]]])
  if label=='daylag':src['day']=x[b,None]
  for full in ([False,True] if label=='paired' else [False]):
   aa,bb=evaluate(a,T,j[b],src,label+('_existing' if full else ''),full)
   bg+=aa;power+=bb
 write('within_background',bg,'sample model metric subset cal_windows cal_segments windows segments cut background mae')
 write('within_detection',power,'sample model metric amplitude subset windows segments success retention')
 cache('within',data=data)
 print('COMPLETE')
if __name__=='__main__':main()
