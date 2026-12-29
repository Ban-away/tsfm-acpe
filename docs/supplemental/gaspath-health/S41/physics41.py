"""Physical cross-checks. Changes and associations only; no event labels."""
from sample41 import *
from matched37 import minute
import base40 as old
def scan():
 a=np.load(R/'extra.npz');v=a['v']
 get=lambda j:v[:,fields.index(j)]
 rows=[]
 U=(get(81)+get(82))*500;D1=(get(84)+get(85))*500
 F=get(86);T=np.stack([get(j) for j in probes],1)
 elec=np.sqrt(3)*get(154)*get(166)*get(163)
 for s,e in [(60,180),(90,210),(120,240),(30,120)]:
  delta=lambda x:np.median(x[600+s:600+e],axis=0)-np.median(x[600-e:600-s],axis=0)
  td=delta(T);gain=100*delta(F)/np.median(F[600-e:600-s])
  rows.append([s,e,delta(get(6)),delta(get(155)),delta(get(515)),delta(elec),delta(U),delta(D1),delta(U-D1),delta(F),gain,delta(get(60))*1000,delta(get(262)),delta(T.mean(1)),sum(td<0),np.min(td),np.max(td),delta(np.ptp(T,axis=1))])
 save('contrast',rows,'inner outer given power other_power electrical upstream downstream valve_drop volume volume_pct pressure shaft temperature down lowest highest spread')
 m,q=minute();b=np.load(R/'extra_min.npz')['x'];g=m.segment.to_numpy();us=m.usable.to_numpy()
 k=int(np.load('runs/s18_codex/focused_seconds.npz')['anchor']);case=g[k];assert us[k]
 assert np.isfinite(b[us,:4]).all()
 X=np.column_stack([q(6),q(155),(q(90)+q(94))/2,q(66),q(86),500*(b[:,0]+b[:,1]),500*(b[:,2]+b[:,3]),1000*q(60),q(262),np.mean([q(j) for j in probes],0),q(487),1000*(b[:,0]-b[:,1]),1000*(b[:,2]-b[:,3])])
 j=np.flatnonzero(us)[3:-3]
 j=j[(g[j-3]==g[j])&(g[j+2]==g[j])&us[j-3]&us[j+2]]
 win=j[:,None]+np.arange(-3,3)
 assert us[win].all() and (g[win]==g[j,None]).all()
 assert (np.diff(m.index.values.astype('datetime64[m]').astype(int))[win[:,:-1]]==1).all()
 z=(X[j+1]+X[j+2]-X[j-3]-X[j-2])/2
 assert np.isfinite(np.delete(z,10,axis=1)).all();given=X[win,0];good=given.min(1)>0
 match=(np.abs(z[:,1:4])<[50,1,.5]).all(1)
 stable=(np.ptp(given,axis=1)<1e-6)&good&match
 move=(abs(z[:,0])>=50)&good
 assert stable[j==k].item()
 t=z[j==k][0]
 save('center',[[*t]],'given power inlet ambient volume upstream downstream pressure shaft temperature guide up_pair down_pair')
 rows=[];paired=[]
 for label,ok in [('same',stable),('changed',move)]:
  sel=np.flatnonzero(ok&(g[j]!=case))
  a=sel[np.lexsort((j[sel],-abs(z[sel,4]),j[sel]//10))]
  block=j[a]//10;a=a[np.r_[True,np.diff(block)>0]]
  ends=[];last=-10
  for r in a:
   if j[r]>=last+6:ends.append(r);last=j[r]
  ends=np.array(ends);h=g[j[ends]];w=z[ends]
  assert (h!=case).all() and np.all(np.diff(j[ends])>=6)
  for tag,V in [('all',np.ones(len(h),bool)),('from50',abs(w[:,4])>=50),('from100',abs(w[:,4])>=100)]:
   u=w[V];hg=h[V]
   if not len(u):continue
   a,b1,c,d,e1,r,alpha=(u[:,4:11]*np.sign(u[:,4:5])).T
   joint=(b1<0)&(c>0)&(d>0)&(r>0)
   rows.append([label,tag,len(sel),len(hg),len(set(hg)),np.median(a),max(a),np.median(b1),np.median(c),np.median(d),np.median(e1),np.median(r),sum(joint),sum(joint&(u[:,4]<0)),sum(joint&(u[:,4]>0)),sum(joint&(r>=10)),sum(joint&(r>=abs(t[9]))&(d>=abs(t[7]))),sum(joint&(d>=15)&(r>=10)&(e1>=40)),sum((r>=10)&(d>=15))])
   for i,n in [(5,'upstream'),(6,'downstream')]:
    da=u[:,i]+u[:,i+6]/2;db=u[:,i]-u[:,i+6]/2
    paired.append([label,tag,n,len(u),sum(da*db>0),np.median(abs(da-db)),np.quantile(abs(da-db),.95)])
 save('events',rows,'setpoint size candidates slices groups typical_F largest_F upstream downstream pressure speed temperature aligned decreasing increasing T10 as_large_strict joint_large both_large')
 save('pairs',paired,'setpoint size side slices agree median_gap q95_gap')
def residual():
 a=old.data();m,q=minute();t=m.index.values.astype('datetime64[s]').astype(int)
 j=np.searchsorted(t,a['end']-60)[:,None]+np.arange(-29,1)
 fuel=q(86)[j].mean(1);X=a['base'];G=a['rank'];f=a['first']
 b=old.old.solve(a,X,fuel[:,None]);F=fuel-(X@b).ravel()
 c=a['c'];Y=np.c_[F,c];Yp=Y.copy()
 for h in np.unique(G):Yp[G==h]-=Y[G==h].mean(0)
 sel=G<28;w=1/np.bincount(G)[G[sel]]
 coeff=(w*Yp[sel,0])@Yp[sel,1:]/sum(w*Yp[sel,0]**2)
 rows=[];joins=[]
 focus=np.load('runs/s21_codex/base.npz')['case']
 for phase in [0,1,2]:
  groups=np.flatnonzero(a['p'][f]==phase);groups=groups[groups>0]
  u=f[groups]
  delta=Y[u[:,None]+np.arange(48)].mean(1)-Y[u[:,None]+np.arange(-48,0)].mean(1)
  for channel,name in enumerate(['temperature','speed','pressure']):
   val=delta[:,channel+1];x=delta[:,0];L=a['limits'][channel];z=abs(val)>L
   adj=val-coeff[channel]*x
   ix=a['p']==phase;fc=Yp[ix,0];yc=Yp[ix,channel+1]
   w=1/np.bincount(G)[G[ix]];w=w/w.sum()
   rows.append([phase,name,len(groups),coeff[channel],(w*fc)@yc/((w*fc)@fc),np.corrcoef(x,val)[0,1],z.sum(),sum(z&(x*val*coeff[channel]>0)),sum(abs(adj)>L),abs(val).mean(),abs(adj).mean()])
   for drop in (0,1):
    subset=~focus[u] if drop else np.ones(len(u),bool)
    if drop and subset.all():continue
    ix=groups[subset]
    for method in ['plain','fuel']:
     s=c[:,channel] if method=='plain' else c[:,channel]-coeff[channel]*F
     rates=[];obs=[];orig=[]
     for h in ix:
      st=f[h];end=a['last'][h];y=s[st+48:end]-s[st-48:st].mean()
      b0=old.signs(y,L)!=0
      obs.append(b0.sum());rates.append(b0.mean())
      x0=c[st+48:end,channel]-c[st-48:st,channel].mean()
      orig.append(sum((old.signs(x0,L)!=0)&b0))
     joins.append([phase,name,drop,method,len(ix),sum(obs),sum(orig),np.mean(rates)])
 save('level',rows,'phase measure transitions early_beta within_beta gap_correlation over aligned after mean_abs adjusted_abs')
 save('projection',joins,'phase measure exclude_focus method groups count overlap equal')
if __name__=='__main__':scan();residual()
