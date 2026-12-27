from common9 import *
from base20 import *
def main():
 lock=guard('cohort')
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 focus=m.segment.values[int(np.load('runs/s18_codex/focused_seconds.npz')['anchor'])]
 k=I[(s!=focus)&settled];keep=[]
 for j in np.array_split(k,25):
  w=q[j,None]+np.arange(-29,1)
  pw=x[w,1];cmd=x[q[j,None]+np.arange(-63,1),0]
  use=(np.ptp(cmd,1)<.1)&(np.ptp(pw,1)<=50)&(np.max(aux[w,2],1)<=100)&(np.ptp(x[w,2],1)<=1)&(np.ptp(x[w,3],1)<=.5)
  keep.append(j[use])
 pool=np.concatenate(keep)
 ids=[]
 for j in pool:
  if not ids or s[j]!=s[ids[-1]] or tm[j]-tm[ids[-1]]>=65:ids.append(j)
 ids=np.array(ids);g=s[ids]
 assert (np.diff(tm[ids])>=64).all() and (np.diff(q[ids])>=64).all()
 w=q[ids,None]+np.arange(-63,1)
 assert (m.segment.values[w]==g[:,None]).all()
 hist=np.concatenate([x[w,1:],y[w,1:3]],2)
 T=(y[w[:,-30:],:1]+y[w[:,-30:],3:]).mean(1)
 assert np.isfinite(T).all() and np.isfinite(hist).all()
 a=np.c_[g,first[ids],last[ids],cal[ids]+2*te[ids],tm[ids]].astype('int64')
 assert (a[:,1]<=a[:,4]-63).all() and (a[:,2]>=a[:,4]).all()
 for k in range(2):assert a[a[:,3]==k,2].max()<a[a[:,3]==k+1,1].min()
 cache('stable',a=a,hist=hist,T=T,ids=ids)
 rows=[];cover=[];z=hist[:,-30:].mean(1)
 for phase in range(3):
  b=a[:,3]==phase;rows.append([phase,b.sum(),len(set(g[b]))])
  if not phase:continue
  js=np.flatnonzero(b)
  for policy in (['fit','past'] if phase==1 else ['fit','cal','static','past']):
   cnt=[]
   for j in js:
    r=refs(a,j,policy);d=distance(z,r,j)
    cnt.append([len(set(g[r[(d[:,:n]<=w).all(1)]])) for n in [3,5] for w in [1,2]])
   for l,(n,w) in enumerate([(3,1),(3,2),(5,1),(5,2)]):
    c=np.array(cnt)[:,l]
    cover.append([phase,policy,n,w,len(js),*(v for kk in (1,3,5) for v in [(c>=kk).sum(),len(set(g[js[c>=kk]]))]),np.median(c)])
 write('cohort',rows,'period windows segments')
 write('support',cover,'period bank channels factor windows one seg1 three seg3 five seg5 median')
 print('COMPLETE',rows)
if __name__=='__main__':main()
