from data10 import raw,tb,view,meanby,atomic,v4,Path,np,pd,sys,hashlib,fcntl
D=Path('reports/s11_codex'); R=Path('runs/s11_codex'); old=Path('runs/s10_codex')
def lock(name):
 z=(R/(name+'.lock')).open('a');fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB);return z
def history(w):
 return np.stack([w[:,:,4]/np.sqrt((w[:,:,6]+273.15)/288.15),1000*w[:,:,5],w[:,:,9],w[:,:,10]],2)
def split(t,g):
 yr=t.astype('datetime64[Y]').astype(int)+1970
 masks=[yr<2023,yr==2023,yr>=2024]
 for j in range(3):
  for k in range(j+1,3):
   a,b=masks[j],masks[k]
   assert not set(g[a])&set(g[b]) and t[a].max()+np.timedelta64(161,'s')<t[b].min()
 return masks
def thin(t,h):
 keep=np.zeros(len(t),bool);last=-np.inf
 for j,u in enumerate(t.astype('datetime64[s]').astype(int)):
  if u-last>64+h:keep[j]=True;last=u
 return keep
def build():
 ts=tb.time.values.astype('datetime64[s]')[:,None]+np.arange(-256,161)*np.timedelta64(1,'s')
 k=np.isfinite(raw).all(2)
 t,ix,inv=np.unique(ts[k],return_index=True,return_inverse=True)
 x=raw[k][ix];assert np.array_equal(x[inv],raw[k])
 m=pd.read_pickle(v4/'minmask.pkl').reindex(t.astype('datetime64[m]'))
 assert m.usable.all() and not m.isna().any().any()
 s=m.segment.values
 assert (s[inv]==np.broadcast_to(tb.seg.values[:,None],ts.shape)[k]).all()
 valid=(x[:,1]>=1200)&(x[:,4]>=10000)&(x[:,8]>=7000)
 gap=np.abs(x[:,0]-x[:,1])
 scan=np.lib.stride_tricks.sliding_window_view
 def pick(h):
  n=65+h;j=np.arange(64,len(t)-h)
  a=(t[j+h]-t[j-64]==np.timedelta64(n-1,'s'))&scan(valid,n).all(1)&(np.ptp(scan(s,n),1)==0)
  a&=(np.ptp(scan(x[:,0],h+17)[48:],1)<=1)&(scan(gap,8)[56:56+len(j)].mean(1)<=100)
  picks=[]
  for i in j[a]:
   if not picks or t[i]-t[picks[-1]]>=np.timedelta64(16,'s'):picks.append(i)
  return np.array(picks)
 j=pick(32);k=pick(96)
 # Each distinct anchor is sent to the model just once.
 u=np.union1d(j,k)
 z=x[u[:,None]+np.arange(-64,0)]
 assert not np.isin(t[u],tb.time.values.astype('datetime64[s]')).any()
 out=dict(pre=z,time=t[u],run=s[u]);counts=[]
 for h,w in [(32,j),(96,k)]:
  target=x[w[:,None]+np.arange(0,h+1)]
  ind=np.searchsorted(u,w)
  moving=np.ptp(z[ind,:,0],1)>=60
  keep=thin(t[w],h)
  out['i'+str(h)]=ind;out['y'+str(h)]=history(target)-history(z[ind,-8:]).mean(1,keepdims=True)
  for label,a in zip(['fit','cal','late'],split(t[w],s[w])):
   counts.append([h,label,a.sum(),len(set(s[w][a])),sum(a&moving),sum(a&keep),len(set(s[w][a&keep]))])
 # All anchors and steps split together with complete segment isolation.
 split(np.r_[t[u],ts[:,256]],np.r_[s[u],tb.seg.values])
 print(len(t),len(u))
 p=pd.DataFrame(counts,columns='seconds period windows runs recent_step separated separated_runs'.split())
 print(p.to_string(index=False));p.to_csv(D/'support.csv',index=False)
 atomic(R/'hold.npz',**out)
if __name__=='__main__':build()
