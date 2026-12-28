from common31 import *
def main():
 h=lock('short')
 d=np.load('runs/sec_v5/base.npz');u=d['s'];t=d['tm'];q=d['q']
 cuts=np.load('runs/sec_v5/selected.npz')['cuts']
 p=(d['first']>=cuts[1]).astype(int)+(d['first']>=cuts[2]).astype(int)
 assert ((d['last']<cuts[1])|((d['first']>=cuts[1])&(d['last']<cuts[2]))|(d['first']>=cuts[2])).all()
 s=np.r_[0,np.flatnonzero(np.diff(u))+1];e=np.r_[s[1:]-1,len(u)-1]
 assert len(s)==190==len(np.unique(u))
 assert (np.diff(t)[u[1:]==u[:-1]]==5).all()
 a=np.concatenate([np.arange(i,j-12,72) for i,j in zip(s,e) if j>=i+13]);b=a+13
 keys=np.unique(np.r_[s,e,a,b]);ix=q[keys,None]+np.arange(-63,1)
 M=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert (M.segment.values[ix]==u[keys,None]).all() and M.usable.values[ix].all()
 assert np.all(np.diff(M.index.to_numpy(dtype='datetime64[m]').astype(int)[ix],axis=1)==1)
 x=d['x'][ix,1:];y=d['y'][ix]
 assert abs(y[:,:,3:].sum(2)).max()<1.e-6
 full=y[:,:,3:]+y[:,:,:1];c=full-full.mean(2,keepdims=True)
 assert np.max(abs(c-y[:,:,3:]))<1.e-6
 v=np.stack([y[:,:,1]/np.sqrt((x[:,:,1]+273.15)/288.15),y[:,:,2]],2)
 r=np.load(S/'base.npz');Z=r['Z'][r['period']==0]
 raw=full.mean((1,2))-((x.mean(1)-Z.mean(0))/Z.std(0))@r['B']
 X=np.concatenate([x,v,c],2)
 assert np.isfinite(X).all()
 f=p[keys];g=np.searchsorted(s,keys,side='right')-1
 si,ei,i,j=[np.searchsorted(keys,v1) for v1 in (s,e,a,b)]
 assert np.array_equal(g[si],np.arange(len(s))) and np.array_equal(g[ei],g[si])
 assert np.all(g[i]==g[j]) and np.all(t[keys[j]]-t[keys[i]]==65)
 size=e-s+1
 older=np.isin(u[s],np.unique(r['grp']))
 assert np.array_equal(older,size>=300)
 assert np.all(t[s[1:]]-t[e[:-1]]>=65)
 w=np.load('runs/s25_codex/minute.npy',mmap_mode='r')
 tt=w[:,0].astype(int)
 assert np.array_equal(tt[q],t*60) and np.array_equal(w[q,3],d['x'][q,1])
 stop=(abs(w[:,3])<50)&(abs(w[:,8])<10)&(abs(w[:,9])<10)
 # Only the unobserved part between the last minute of A and the first minute of B.
 left=q[e[:-1]]+1;right=q[s[1:]]-63
 outage=np.array([stop[lo:hi].any() for lo,hi in zip(left,right)])
 gap=t[s[1:]]-t[e[:-1]]-64;assert np.all(gap>=1)
 missing=gap!=(right-left)
 tr=f==0;mu=X[tr].mean((0,1));sd=X[tr].std((0,1))
 data=dict(X=(X-mu)/sd,mu=mu,sd=sd,y=raw,period=f,group=g,start=si,end=ei,a=i,b=j,long=older,stop=outage,missing=missing,gap=gap,size=size)
 rows=[]
 for k in (0,1,2):
  ix=f[si[1:]]==k
  rows.append([k,sum(f[si]==k),sum(f==k),sum(f[j]==k),sum(ix),sum(ix&outage),sum(ix&~outage&missing),sum(ix&~outage&~missing),sum(ix&older[1:]&older[:-1])])
 write('short_sample',rows,'fold runs windows controls boundaries stops uncertain no_stop long_pairs')
 save('short',**data);print('PASS',rows)
if __name__=='__main__':main()
