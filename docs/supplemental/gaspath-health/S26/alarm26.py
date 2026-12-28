"""Paired, time-aligned replay at fixed calibration budget. No post-period threshold choice."""
from common26 import *
def percentile(v,g,p=.99):
 # Exact up to accumulated roundoff at ties in the empirical CDF.
 _,u,n=np.unique(g,return_inverse=True,return_counts=True)
 w=1/n[u]
 def one(y):
  i=np.argsort(y,kind='stable')
  return y[i[np.searchsorted(np.cumsum(w[i]),p*len(n)-1.e-10)]]
 return np.array([one(y) for y in v.T])
def calibrate(v,g,c):
 assert np.isfinite(v).all()
 sc=percentile(v[c],g[c])
 assert sc.min()>0
 return sc
def slow(r):
 x=r.mean(-1,keepdims=True)
 return np.concatenate([x,r-x],axis=-1)
def two(v,b):
 return np.sign(v)*np.minimum(abs(v),abs(b))*(v*b>0)
def levels(v):
 return np.column_stack([abs(v[:,0]),abs(v[:,1:]).max(1)])
def quick(v):
 return np.column_stack([abs(v[:,:,0]).max(1),abs(v[:,:,1]).max(1),abs(v[:,:,2]).max(1),abs(v[:,:,3:]).max((1,2))])
def normalize(a,err):
 tr=a['f']==0
 pow=a['power'];g=a['g']
 x=np.log1p(pow/30);x=np.column_stack([np.ones(len(x)),x])
 z=quick(err)
 from fit23 import groupwt
 w=groupwt(g[tr]);xx=x[tr]
 coef=np.linalg.solve((xx.T*w)@xx+np.eye(2)*.01,(xx.T*w)@np.log(z[tr]+[1,.1,.02,.02]))
 r=np.exp(((x-np.average(xx,0,weights=w))@coef).clip(-np.log(3),np.log(3)))
 return r[:,None,[0,1,2]+[3]*8]
def specs():
 return {'short':('dual',None),'long':(None,'transport'),'joint':('dual','transport'),
 'plain':('power','first'),'prior':('triple','bounded'),'linear':('linear','first'),
 'basic_long':(None,'bounded'),'basic_short':('triple',None),'hold':('hold','first'),
 'reverse':('reverse','transport'),'swap_short':('triple','transport'),'swap_long':('dual','bounded'),
 'cross':(None,'cross'),'external':('dual','cross')}
def main():
 guard=lock('alarms')
 a=data();L=dict(np.load(R/'reference.npz'));s=dict(np.load(R/'short.npz'));j=L['j']
 g=a['grp'][j];f=a['period'][j];age=a['step'][j];idx=np.searchsorted(s['i'],j)
 assert np.array_equal(s['i'][idx],j)
 valid=age>=51;c=valid&(f==1);b=valid&(f==2)
 assert c.sum()==7128 and b.sum()==16551 and (g[valid]==np.roll(g,1)[valid]).all()
 aligned=np.load(R/'aligned.npz')
 meta={'f':aligned['f'],'g':aligned['g'],'power':s['movement']}
 short={};long={}
 for nm in ['linear','hold','power','triple','dual','reverse']:
  scale=normalize(meta,s[nm])[idx]
  v=s[nm][idx]/scale
  r=quick(v);sc=calibrate(r,g,c)
  short[nm]=(v,scale,sc,r/sc)
 for nm in ['transport','bounded','cross','first']:
  v=slow(L[nm]);pr=np.roll(v,1,axis=0);q=levels(two(v,pr));sc=calibrate(q,g,c)
  long[nm]=(v,pr,sc,q/sc)
 thresholds={};bg=[];cuts=[]
 for name,(u,v) in specs().items():
  z=np.stack([m for m in [short[u][3].max(1) if u else np.zeros(len(j)),long[v][3].max(1) if v else np.zeros(len(j))]],1)
  peak=z.max(1);cut=calibrate(peak[:,None],g,c)[0];alarm=peak>cut
  thresholds[name]=(cut,alarm)
  units=np.r_[short[u][2] if u else np.zeros(4),long[v][2] if v else np.zeros(2)]*cut
  cuts.append([name,cut,*units])
  for group,b0 in [('cal',c),('late',b),('supported',b&(L['r3']<=1)),('weak',b&(L['r3']>1)),('changing',b&(s['movement'][idx]>=60))]:
   # Episodes only merge contiguous rows from the same segment within the stratum.
   hits=b0&alarm;episodes=hits&(~np.roll(hits,1)|(np.roll(g,1)!=g))
   rate=by(alarm[b0],g[b0])
   bg.append([name,group,b0.sum(),len(rate),hits.sum(),episodes.sum(),sum(rate>0),rate.mean(),hits.sum()/b0.sum(),by((z[b0]>cut).all(1),g[b0]).mean()])
 write('budget',cuts,'method factor speed pressure dynamic_common dynamic_local level_common level_local')
 write('background',bg,'method stratum points groups positives episodes active_groups balanced pooled both')
 tr=dict(np.load(S/'trials.npz'));sel=np.flatnonzero(tr['a'][:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==k) for k in sel]);P=tr['p'][ii];loc=np.searchsorted(j,tr['j'][ii])
 assert (j[loc]==tr['j'][ii]).all() and (np.diff(loc)==1).all()
 gain=P[:,:,-1]-np.einsum('ijk,ijk->ij',P[:,:,:-1],L['W'][loc])
 assert gain[:,144:288].min()>=.79999
 q=loc[:,144:288].ravel();groups=g[q];gain0=gain[:,144:288].ravel();gain1=gain[:,143:287].ravel()
 assert len(q)==4320 and b[q].all() and len(set(groups))==16
 assert np.all(g[q-1]==groups)
 rows=[];deltas=[];probes=[]
 for event in ('plateau','pulse','combined','existing'):
  for role in ('common','single'):
   counts={k:np.zeros((len(q),4)) for k in specs()};single=[]
   for probe in ([0] if role=='common' else range(1,9)):
    keep={k:[] for k in specs()}
    for sign in (-1,1):
     inc=np.zeros(8)
     if probe:inc[probe-1]=2*sign
     else:inc[:]=2*sign
     v=slow(inc[None,:])[0]
     ds=np.r_[0,0,v] if event in ('pulse','combined') else np.zeros(11)
     dstar={};lstar={}
     for nm,(e,h,sc,_) in short.items():
      V=e[q]+ds/h[q];win=quick(V)/sc
      target=(sign*V[:,:,2+probe]).max(1)/sc[3 if probe else 2]
      dstar[nm]=(win.max(1),target)
     for nm,(e,pr,sc,_) in long.items():
      if event=='existing':
       x=y=float(nm=='cross')
      elif event=='pulse':x=y=0.
      elif nm in ('transport','bounded'):x=gain0[:,None];y=gain1[:,None]
      else:x=1.;y=143.5/144.*np.ones((len(q),1));y.reshape(-1,144)[:,1:]=1.
      if event in ('pulse','combined'):x=x+96/1800.
      res=two(e[q]+x*v,pr[q]+y*v)
      lstar[nm]=((levels(res)/sc).max(1),sign*res[:,probe]/sc[int(probe>0)])
     for name,(su,lo) in specs().items():
      cut,base=thresholds[name];clean=~base[q]
      z0=np.zeros(len(q))
      d,dt=dstar.get(su,(z0,z0));l,lt=lstar.get(lo,(z0,z0))
      det=clean&(np.maximum(d,l)>cut);right=clean&(np.maximum(dt,lt)>cut)
      both=clean&(dt>cut)&(lt>cut)
      assert not (right&~det).any()
      keep[name].append(np.column_stack([clean,det,right,both]))
    for name in counts:
     z=np.mean(keep[name],0)
     counts[name]+=z/(8 if probe else 1)
     if probe and name in ('joint','prior','short','long'):probes.append([event,name,probe,*by(z,groups).mean(0)])
   stats={}
   for name,out in counts.items():
    u=by(out,groups);stats[name]=u
    rows.append([event,role,name,len(u),len(q),*u.mean(0),*interval(u[:,2])])
   for name,base in [('joint','short'),('joint','long'),('joint','prior'),('joint','plain'),('joint','linear'),('joint','reverse'),('joint','swap_short'),('joint','swap_long'),('long','basic_long'),('short','basic_short')]:
    delta=stats[name][:,2]-stats[base][:,2]
    deltas.append([event,role,name,base,len(delta),sum(delta>1e-10),delta.mean(),*interval(delta)])
 write('replay',rows,'event role method groups points clean additional directional simultaneous low high')
 write('probe_replay',probes,'event method probe clean additional directional simultaneous')
 write('replay_gain',deltas,'event role method baseline groups improved difference low high')
 print('COMPLETE alarms')
if __name__=='__main__':main()
