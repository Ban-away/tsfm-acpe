"""Rebuild from S36 window definitions, retain the previously masked measurement trajectory separately."""
from common44 import *
def main():
 h=lock('data')
 if (R/'bench.npz').exists():raise RuntimeError('existing bench')
 o=dict(np.load(A/'bench.npz'))
 a=np.load('runs/s26_codex/aligned.npz');prior=np.load('runs/s34_codex/sample.npz')
 ix=prior['ix'][prior['p']<3]
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 minute=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 tail=m[(m.index>=pd.Timestamp('2024-01-01'))&m.usable&~m.segment.isin(a['g'])]
 def starts(frame,stride):
  s=[];q=[]
  for group,b in frame.groupby('segment'):
   t=b.index.to_numpy(dtype='datetime64[s]').astype(int)
   assert (np.diff(t)==60).all()
   dates=np.arange(t[0],t[-1]+60-415,416*stride)
   s.extend(dates);q.extend([group]*len(dates))
  return s,q
 short,sg=starts(tail,1)
 late,lg=starts(m[m.usable&m.segment.isin(o['g'][o['p']==2])],4)
 n=len(ix)
 start=np.r_[a['t'][ix]-320,short,late].astype(int)
 g=np.r_[a['g'][ix],sg,lg];p=np.r_[a['f'][ix],np.full(len(short),3),np.full(len(late),4)]
 assert not set(g[p<2])&set(g[p>=2])
 assert start[p==0].max()+416<=start[p==1].min() and start[p==1].max()+416<=start[p>=2].min()
 assert (np.diff(start[p==4])>=416).all()
 pos=(start[:,None]+np.r_[np.arange(0,416,60),415])//60
 j=np.searchsorted(minute,pos)
 assert np.all(minute[j]==pos) and m.usable.values[j].all() and np.all(g[:,None]==m.segment.values[j])
 w=np.zeros((len(g),416,4));c=np.zeros((len(g),3));ok=np.zeros(len(g),bool);seen=np.zeros(len(g),int)
 for path in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
  x=np.load(path,mmap_mode='r')
  pick=np.flatnonzero((start+415>=x[0,0])&(start+415<=x[-1,0]))
  if 'suffix' in locals():x=np.concatenate([suffix,x])
  suffix=np.array(x[-420:]);t=x[:,0].astype(int)
  for off in range(0,len(pick),128):
   idx=pick[off:off+128];u=np.searchsorted(t,start[idx])
   block=x[(u[:,None]+np.arange(416)).clip(0,len(x)-1)]
   b=(block[:,:,0]==start[idx,None]+np.arange(416))&np.isfinite(block).all(-1)&(block[:,:,2]>=1200)&(block[:,:,5]>=10000)&(block[:,:,10]>=7000)
   ok[idx]=b.all(1);seen[idx]+=1
   T=block[:,:,7:9].mean(2)
   w[idx]=np.stack([block[:,:,2],block[:,:,5]/np.sqrt((T+273.15)/288.15),block[:,:,6]*1000,block[:,:,-8:].mean(2)],2)
   c[idx]=np.stack([block[:,312:320,2].mean(1),T[:,312:320].mean(1),block[:,312:320,9].mean(1)],1)
 assert seen.max()==1 and ok[:n].all()
 w=w[ok];p=p[ok];g=g[ok];start=start[ok];c=c[ok]
 z=w-w[:,312:320].mean(1,keepdims=True)
 y=z[:,-16:,1:].mean(1)
 truth=z[:,320:,1:].copy()
 assert np.isfinite(truth).all()
 z[:,320:,1:]=0
 z=z.astype('f')
 old=p<4
 for k,v in {'g':g,'p':p,'y':y,'x':z}.items():assert np.array_equal(o[k],v[old]),k
 _,first,inv=np.unique(start,return_index=True,return_inverse=True)
 assert np.array_equal(z[first][inv],z)
 assert np.isfinite(z).all() and np.isfinite(c).all() and np.isfinite(y).all()
 cut=np.quantile(np.ptp(z[p==1,:,0].astype(float),1),.99)
 full=np.ptp(z[:,:,0].astype(float),1)
 span=np.ptp(z[:,312:,0].astype(float),1)
 order=np.sort(start[p==2]);j=np.searchsorted(order,start[p==4])
 gap=np.minimum(abs(order[j.clip(0,len(order)-1)]-start[p==4]),abs(order[(j-1).clip(0,len(order)-1)]-start[p==4]))
 overlap=np.zeros(len(p),bool);overlap[p==4]=gap<416
 hi=span>cut;rows=[];ex=[]
 for phase in range(5):
  mask=p==phase
  for label,f in [('all',mask),('active',mask&hi),('history',mask&~hi&(full>cut)),('quiet',mask&(full<=cut))]:
   q=np.quantile(span[f],[.5,.9,1])
   rows.append([phase,label,f.sum(),len(set(g[f])),sum(overlap[f]),sum(f&(span>500)),cut,*q])
   if phase in (2,3):
    r=(o['y']-np.load(A/'predictions.npz')['split'])[f[old]]
    limit=pd.read_csv('reports/s35_codex/limits.csv').set_index('method').loc['split'].to_numpy()
    alarm=abs(r)/limit[:3]>limit[-1]
    ex.append([phase,label,len(r),alarm.any(1).sum(),*alarm.sum(0)])
 write('scope',rows,'phase subset windows groups shared extreme cut median p90 maximum')
 write('origin',ex,'phase subset windows alarms speed pressure temperature')
 old=dict(np.load('runs/s36_codex/bench.npz'))
 for k,v in dict(x=z,y=y,g=g,p=p,c=c,dp=z[:,-8:,0].astype(float).mean(1),span=span,hi=hi,overlap=overlap,first=first,inv=inv).items():
  assert np.array_equal(old[k],v),k
 assert not set(g[p==0])&set(g[p==1])
 assert np.all(truth[first][inv]==truth)
 save('bench',truth=truth,start=start)
 write('audit',[[len(g),len(first),len(set(g)),truth.size,np.max(abs(truth[:,-16:].mean(1)-y)),(z[:,320:,1:]!=0).sum(),np.min(start[p==1])-np.max(start[p==0])-416,np.min(start[p>=2])-np.max(start[p==1])-416]],'windows unique segments direct_measurements target_error unmasked gap01 gap12')
 print('complete',len(g),len(first))
if __name__=='__main__':main()
