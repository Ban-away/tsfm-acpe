from common35 import *
def main():
 h=lock('bench')
 if (R/'bench.npz').exists():raise RuntimeError('frozen')
 a=np.load('runs/s26_codex/aligned.npz');prior=np.load('runs/s34_codex/sample.npz')
 keep=prior['p']<3;ix=prior['ix'][keep];n=len(ix)
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert m.index.is_unique and m.index.is_monotonic_increasing
 minute=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 tail=m[(m.index>=pd.Timestamp('2024-01-01'))&m.usable&~m.segment.isin(a['g'])]
 other=[];og=[]
 for group,frame in tail.groupby('segment'):
  tt=frame.index.to_numpy(dtype='datetime64[s]').astype(int)
  assert (np.diff(tt)==60).all()
  s=np.arange(tt[0],tt[-1]+60-415,416);other.extend(s);og.extend([group]*len(s))
 g=np.r_[a['g'][ix],og];p=np.r_[a['f'][ix],np.full(len(og),3)]
 start=np.r_[a['t'][ix]-320,other]
 assert all(not set(g[p==k])&set(g[p!=k]) for k in range(4))
 assert (np.diff(np.sort(start))>=160).all()
 order=np.argsort(start);shared=np.diff(start[order])<416
 assert (g[order][:-1][shared]==g[order][1:][shared]).all() and (np.diff(start[n:])>=416).all()
 assert start[p==0].max()+416<=start[p==1].min() and start[p==1].max()+416<=start[p>=2].min()
 pos=(start[:,None]+np.r_[np.arange(0,416,60),415])//60
 j=np.searchsorted(minute,pos)
 assert np.all(minute[j]==pos) and m.usable.values[j].all() and np.all(g[:,None]==m.segment.values[j])
 w=np.empty((len(g),416,4));ok=np.zeros(len(g),bool);dp=np.zeros(len(g))
 for path in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
  x=np.load(path,mmap_mode='r')
  pick=np.flatnonzero((start+415>=x[0,0])&(start+415<=x[-1,0]))
  if 'suffix' in locals():x=np.concatenate([suffix,x])
  suffix=np.array(x[-420:]);t=x[:,0].astype(int)
  for off in range(0,len(pick),128):
   idx=pick[off:off+128];u=np.searchsorted(t,start[idx])
   block=x[(u[:,None]+np.arange(416)).clip(0,len(x)-1)]
   b=(block[:,:,0]==start[idx,None]+np.arange(416))&np.isfinite(block).all(-1)&(block[:,:,2]>=1200)&(block[:,:,5]>=10000)&(block[:,:,10]>=7000)
   assert not ok[idx].any()
   ok[idx]=b.all(1)
   Tc=block[:,:,7:9].mean(2)
   w[idx]=np.stack([block[:,:,2],block[:,:,5]/np.sqrt((Tc+273.15)/288.15),block[:,:,6]*1000,block[:,:,-8:].mean(2)],2)
 assert ok[:n].all() and ok[n:].any()
 w=w[ok];p=p[ok];g=g[ok]
 err=abs(w[:n,:,0]-prior['w'][keep,:,0]).max()
 terr=abs(w[:n,:320,3]-prior['w'][keep,:320,1]).max()
 assert err<1e-6 and terr<1e-6
 z=w-w[:,312:320].mean(1,keepdims=True)
 y=z[:,-16:,1:].mean(1)
 assert abs(y[:n,2]-prior['y'][keep]).max()<1e-6
 from base32 import inputs
 match,truth=inputs(a['w'][ix])
 assert np.allclose(z[:n,256:320],match[:,:64],atol=1.e-5)
 z[:,320:,1:]=0
 assert np.isfinite(z).all() and (abs(z[:,320:,1:])==0).all()
 rows=[]
 for q in range(4):
  s=p==q
  rows.append([q,len(set(g[s])),sum(s),sum(abs(z[s,-8:,0].mean(1))>=60)])
 write('scope',rows,'phase groups windows moving')
 write('audit',[[len(set(tail.segment)),len(og),sum(ok[n:]),err,terr,np.diff(np.sort(start[ok])).min(),shared.sum()]],'candidate_groups candidates retained power_gap temperature_gap interval shared')
 save('bench',x=z.astype('f'),p=p,g=g,y=y,dp=z[:,-8:,0].mean(1))
 print('ok',rows)
if __name__=='__main__':main()
