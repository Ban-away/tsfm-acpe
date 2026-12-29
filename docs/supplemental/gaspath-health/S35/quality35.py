from common35 import *
import json
def main():
 h=lock('quality')
 root=Path('runs/minute_v1');names=json.loads((root/'fields.json').read_text())
 source=np.memmap(root/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(names))
 names=[x.replace('_mean','') for x in names]
 t=source[:,names.index('time')];i=np.argsort(t);t=t[i];gap=np.r_[True,np.diff(t)!=60]
 M=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert (np.diff(t)>0).all() and np.array_equal(t+28800,M.index.values.astype('datetime64[s]').astype(int))
 def x(c):return source[i,names.index('P'+str(c))]
 def frozen(v):
  keep=np.r_[False,v[1:]==v[:-1]]&~gap
  j=np.arange(len(t));return j-np.maximum.accumulate(np.where(keep,0,j))>=14
 a=np.column_stack([x(k) for k in (220,221,222,223,224,227,228,229)])
 pair=(x(90)>=0)&(x(90)<=55)&(x(94)>=0)&(x(94)<=55)&(abs(x(90)-x(94))<=2)
 z=x('155_count')
 rules={'all':np.ones(len(t),bool),'power':x(155)>1000,'running':(x(262)>5000)&(x(60)>.1)&(x(279)>200)&(x(263)>7000),
        'counts':(x('60_count')==z)&(x('262_count')==z)&(x('279_count')==z)&(z>=1000),
        'inlet':pair&(x(66)>=85)&(x(66)<=110),'inlet_motion':~frozen(x(90))&~frozen(x(94)),
        'probe_data':np.isfinite(a).all(1),'probe_motion':~np.any([frozen(v) for v in a.T],0),
        'probe_mean':abs(x(279)-a.mean(1))<=1}
 rows=[];q=np.ones(len(t),bool)
 for key,r in rules.items():
  rows.append([key,sum(q),sum(q&~r),sum(q&r)]);q&=r
 assert np.array_equal(q,M.usable.values)
 assert np.array_equal(np.cumsum(gap|~q),M.segment.values)
 write('quality',rows,'rule before excluded retained')
 # Verify reused window membership and construct evaluation-only nonoverlap subset.
 d=data();p=d['p'];g=d['g'];a=np.load('runs/s26_codex/aligned.npz');old=np.load('runs/s34_codex/sample.npz')
 u=a['t'][old['ix'][old['p']<3]];assert (np.diff(u)>=160).all()
 z=np.ones(len(p),bool);last=-np.inf
 for j,stamp in enumerate(u):
  if stamp<last+416:z[j]=False
  else:last=stamp
 assert (np.diff(u[z[:len(u)]])>=416).all()
 assert np.all(g[1:len(u)][np.diff(u)<416]==g[:len(u)-1][np.diff(u)<416])
 rows=[]
 for period in range(4):
  b=p==period
  rows.append([period,b.sum(),len(set(g[b])),sum(b&z),len(set(g[b&z]))])
 write('nonoverlap',rows,'phase initial groups kept remaining_groups')
 save('thin',thin=z)
 print('ok',q.sum(),rows)
if __name__=='__main__':main()
