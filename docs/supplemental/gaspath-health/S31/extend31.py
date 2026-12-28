from common31 import *
def build():
 h=lock('window')
 d=dict(np.load(R/'short.npz'));c=np.load('runs/sec_v5/base.npz')
 s=np.r_[0,np.flatnonzero(np.diff(c['s']))+1];e=np.r_[s[1:]-1,len(c['s'])-1]
 a=np.concatenate([np.arange(i,j-12,72) for i,j in zip(s,e) if j>=i+13]);keys=np.unique(np.r_[s,e,a,a+13])
 orig=np.concatenate([np.arange(i,j+1,13) for i,j in zip(s,e)])
 g=np.searchsorted(s,orig,side='right')-1
 u,v,k=np.intersect1d(orig,keys,return_indices=True)
 loc=np.full(len(orig),-1);loc[v]=k
 f=d['period'][d['start']][g];q=c['q'][orig];ix=q[:,None]+np.arange(-63,1)
 assert np.all(np.diff(q)[np.diff(g)==0]==65)
 M=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert (M.segment.values[ix]==c['s'][orig,None]).all() and M.usable.values[ix].all()
 assert np.all(np.diff(M.index.to_numpy(dtype='datetime64[m]').astype(int)[ix],axis=1)==1)
 X=c['x'][ix,1:];x=(X-d['mu'][:3])/d['sd'][:3];r=np.load(S/'base.npz')
 Z=r['Z'][r['period']==0]
 Y=c['y'][ix,0].mean(1);y=Y-((X.mean(1)-Z.mean(0))/Z.std(0))@r['B']
 assert np.allclose(x[v],d['X'][k,:,:3]) and np.allclose(d['y'][k],y[v]) and np.array_equal(d['group'][k],g[v])
 t=np.load('runs/s18_codex/focused_seconds.npz')['anchor'].item()
 A=np.flatnonzero((q>=t)&(q-63<=t))
 print('counts',len(g),len(v),len(g)-len(v),len(A))
 save('extend',g=g,raw=Y,y=y,period=f,loc=loc,x=x,q=q,t=t,orig=orig,minute=ix[:,0],step=(orig-s[g])//13)
if __name__=='__main__':build()
