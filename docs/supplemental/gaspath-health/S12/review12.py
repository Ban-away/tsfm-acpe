from fit12 import *
from data10 import raw
src=np.load('runs/s11_codex/hold.npz');i=src['i96']
tt=src['time'][i];gg=src['run'][i]
assert not (set(gg)&set(g))
tim=tb.time.values.astype('datetime64[s]')[:,None]+np.arange(-256,161)*np.timedelta64(1,'s')
k=np.isfinite(raw).all(2)
uu,idx=np.unique(tim[k],return_index=True)
pos=np.searchsorted(uu,tt)
ix=pos[:,None]+np.arange(-64,96)
assert (np.diff(uu[ix],axis=1)==np.timedelta64(1,'s')).all()
z=raw[k][idx][ix]
assert np.array_equal(src['pre'][i],z[:,:64])
yy=(z[:,64:,11:]-z[:,56:64,11:].mean(1,keepdims=True)).reshape(len(i),6,16,8).mean(2)
pr={'hold':np.zeros_like(yy)}
for key in ['isolated','full','uni','raw']:
 b=np.load(R/f'challenge0_{key}.npz')['out']
 pr[key]=b.reshape(len(i),6,16,8).mean(2)
test=tt.astype('datetime64[Y]').astype(int)+1970>=2024
recent=np.ptp(z[:,:64,0],1)
rows=[]
for label,keep in [('late',test),('recent',test&(recent>=60)),('flat',test&(recent<=1))]:
 for key,p in pr.items():
  b=by(abs(yy[keep]-p[keep]).mean((1,2)),gg[keep])
  e=b-by(abs(yy[keep]-pr['isolated'][keep]).mean((1,2)),gg[keep])
  lo,hi=np.quantile(np.random.default_rng(42).choice(e,(5000,len(e))).mean(1),[.025,.975])
  c,l=parts(yy[keep]-p[keep])
  rows.append([label,key,keep.sum(),len(b),avg(abs(c).mean((1,2)),gg[keep]),avg(abs(l).mean((1,2)),gg[keep]),b.mean(),sum(e>0),lo,hi])
p=pd.DataFrame(rows,columns='subset method windows runs common local probe isolated_better low high'.split())
print(p.round(4).to_string(index=False));p.to_csv(D/'challenge.csv',index=False,float_format='%.8f')
