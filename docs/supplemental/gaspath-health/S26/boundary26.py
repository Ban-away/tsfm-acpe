"""Additional analysis of actual boundaries and independent reference transfer to the first day."""
from common26 import *
def main():
 guard=lock('boundary')
 a=data();g=a['grp'];f=a['period'];start=np.flatnonzero(a['step']==0)
 end=np.r_[start[1:],len(g)]
 v=np.load('runs/s25_codex/minute.npy',mmap_mode='r')
 aligned=np.load(R/'aligned.npz')
 tm=aligned['end'];minutes=v[:,0].astype(int)
 stop=(abs(v[:,3])<50)&(abs(v[:,8])<10)&(abs(v[:,9])<10)
 assert (np.diff(minutes)>0).all() and v.shape[1]==20
 C=a['r'];X=a['dist']
 assert np.allclose(a['temp'].mean(1)-a['z']@a['B'],C)
 old=f==0;stored=[]
 for k,i in enumerate(start):
  if f[i]==0:continue
  # The first eligible endpoint covers its last 30 minutes. Gap starts at previous scored endpoint.
  prev=i-1;gap=(tm[i]-1800-tm[prev])/3600
  b0=np.searchsorted(minutes,tm[prev]);b1=np.searchsorted(minutes,tm[i]-1800)
  assert gap>=0 and minutes[b0]>=tm[prev]
  off=stop[b0:b1].any()
  complete=(b1-b0)==round(gap*60)
  tag='stop' if off else ('continuous' if complete else 'unresolved')
  head=np.arange(i,i+48)
  assert (g[head]==g[i]).all() and np.all(g[i-48:i]==g[prev])
  groups=np.unique(g[:i]);keep=groups[-5:]
  def compare(pool):
   table=[];dist=[]
   for r0 in pool:
    ix=np.flatnonzero(g==r0);assert ix.max()<i
    d=np.linalg.norm(X[head,None]-X[ix],axis=-1)
    j=np.argsort(d,kind='stable')[:,:3]
    table.append(np.median(C[ix[j]],1));dist.append(np.take_along_axis(d,j,axis=1)[:,-1])
   z=np.argsort(dist,axis=0,kind='stable')[:5];est=np.array(table)[z,np.arange(48)]
   return np.mean(np.median(est,0)),np.mean(np.sort(dist,axis=0)[2]<=1)
  fixed,support=compare(np.unique(g[old]));recent,support2=compare(keep)
  prevday=C[i-48:i].mean();target=C[head].mean()
  stored.append([f[i],tag,gap,target-fixed,target-recent,target-prevday,support,support2])
 df=pd.DataFrame(stored,columns='fold reason hours fixed last5 previous fixed_support last5_support'.split())
 rows=[];trial=[];test=df.fold==2;cal=df.fold==1
 assert cal.sum()==17 and test.sum()==30
 for m in ['fixed','last5','previous']:
  for bname,pick in [('cal',cal),('all',test),('stop',test&(df.reason=='stop')),('continuous',test&(df.reason=='continuous')),('unresolved',test&(df.reason=='unresolved')),('gap24',test&(df.hours<=24)),('gaplong',test&(df.hours>24))]:
   if not sum(pick):continue
   u=df[m][pick].values;rows.append([m,bname,len(u),df.hours[pick].median(),df.fixed_support[pick].mean(),df.last5_support[pick].mean(),abs(u).mean(),np.median(abs(u)),np.mean(abs(u)>2)])
  # 17 calibration runs cannot resolve a 1% run-level tail. Use maximum as a descriptive control only.
  threshold=abs(df[m][cal]).max();y=df[m][test].values
  for shape,retained in [('current',1.),('all_recent',float(m=='fixed'))]:
   clean=abs(y)<=threshold;extra=np.mean([clean&(sign*(y+sign*2*retained)>threshold) for sign in (-1,1)])
   trial.append([m,shape,threshold,(~clean).sum(),extra,retained])
 write('gap',rows,'method cohort groups median_hours fixed_support last5_support mae median_abs above_two')
 write('first_day',trial,'method shift threshold background_groups directional retained')
 print('COMPLETE boundary')
if __name__=='__main__':main()
