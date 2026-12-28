"""One source and multiple later run heads. Propagate actual and perturbed traces independently."""
from common31 import *
from fit31 import ci
names=['previous','physical','plain','tangent','mix_tangent','random']
policies=['reset','previous_tail','frozen','ema','limited','capped']
def steps(d,k):
 u=np.arange(k,len(d['start']))
 j=d['start'][u];old=d['end'][u[:,None]+np.arange(-k,0)]
 assert (old<j[:,None]).all()
 return j,old
def reference(hist,name):
 # Hist is in condition-corrected coordinates. Reference at the new day is evaluated before any write.
 x=hist[:,0];last=hist[:,-1];new=x.copy()
 if name=='previous_tail':return last
 if name=='frozen':return x
 if name=='ema':
  for col in hist[:,1:].T:new+=.2*(col-new)
  return new
 if name=='limited':return x+.2*(last-x)
 if name=='capped':return x+np.clip(.2*(last-x),-.4,.4)
 raise KeyError(name)
def replay(x,old,j,policy,scenario,amp):
 y=x[j]+amp
 if policy=='reset':return y-y
 h=x[old].copy()
 if scenario=='including_source':h+=amp
 if scenario=='continuing':h[:,1:]+=amp
 return y-reference(h,policy)
def measure(y,neg,pos,cut):
 quiet=abs(y)<=cut
 hit=np.column_stack([quiet & (neg < -cut),quiet & (pos > cut)])
 return [(~quiet).mean(),hit.mean(),hit.all(1).mean()]
def main():
 lockfile=lock('carry')
 d=load();models=dict(np.load(R/'corrections.npz'));v=d['v'];p=d['period'];a,b=pairs(d)[2:]
 th=shape_dist(v,a,b)[p[b]==0];q1,q2=np.quantile(th,[.75,.9],method='higher')
 errors=[];life=[];witness=[];sensitivity=[];thresholds=[];samples=[];gates=[]
 for k in (1,2,3,5):
  j,i=steps(d,k);cal=p[j]==1;te=p[j]==2
  assert (cal.sum(),te.sum())==(17,30)
  spread=shape_dist(v,i[:,0],j)
  worst=np.max(np.stack([shape_dist(v,i[:,0],d['start'][d['group'][j]-m]) for m in range(k)]),0)
  for tag,thr in [('q75',q1),('q90',q2)]:
   for label,q in [('cal',cal),('post',te)]:
    ok=spread<=thr
    if k==1:
     for strength in [2,4]:
      change=[];common=[]
      for col in range(8):
       for side in (-1,1):
        dv=v[j]-v[i[:,0]];dv[:,col]+=side*strength
        work=dv.std(1)<=thr
        change.append([np.mean(work[q]!=ok[q]),np.sum(q&ok&~work),np.sum(q&~ok&work)])
      sensitivity.append([label,tag,thr,strength,q.sum(),sum(q&ok),*np.mean(change,0)])
    for gate,may in [('endpoints',ok),('entire_path',worst<=thr)]:
     gates.append([k,label,tag,gate,thr,sum(q),sum(q&may),np.mean(may[q])])
  for method in names:
   x=d['y']-models[method]
   for policy in policies:
    if k==1 and policy not in ('previous_tail','reset'):continue
    if method!='previous' and policy=='reset':continue
    r=replay(x,i,j,policy,'current',0.)
    cut=np.max(abs(r[cal]))
    if policy=='reset':cut=2.
    for phase,ix in [('cal',cal),('post',te)]:
     err=abs(r[ix])
     errors.append([method,k,policy,phase,ix.sum(),np.mean(err),np.median(err),np.quantile(err,.9),cut,np.mean(err>cut),sum(err>2),sum(err>4)])
    for scene in ('continuing','current','including_source'):
     for amp in (2.,4.):
      n=replay(x,i,j,policy,scene,-amp);u=replay(x,i,j,policy,scene,amp)
      gain=np.r_[r[te]-n[te],u[te]-r[te]]/amp
      if scene=='including_source':assert abs(gain).max()<1.e-8
      if scene=='continuing' and policy in ('limited','capped'):assert min(gain)>.79999
      if scene=='continuing' and policy=='ema':assert abs(gain-.8**(k-1)).max()<1.e-8
      life.append([method,k,policy,scene,amp,len(gain)//2,gain.min(),gain.mean(),gain.max(),*measure(r[te],n[te],u[te],cut),*measure(r[te],n[te],u[te],2.),*measure(r[te],n[te],u[te],1.)])
      if scene!='continuing' or method not in ('previous','tangent') or policy=='reset':continue
      for tag,ok in [('all',np.ones(len(r),bool)),('q75',spread<=q1),('q90',spread<=q2),('path90',worst<=q2)]:
       for phase,q in [('cal',cal),('post',te)]:
        for label,mask in [('pass',q&ok),('outside',q&~ok)]:
         if mask.sum()==0:continue
         err=abs(r[mask])
         witness.append([method,k,policy,phase,tag,label,amp,sum(mask),sum(q),err.mean(),np.median(err),*measure(r[mask],n[mask],u[mask],2.),*measure(r[mask],n[mask],u[mask],1.)])
    if policy=='reset':continue
    # Symmetric direct shift becomes resolvable in both directions only if |error| is below the gate and amplitude > gate + |error|.
    if k==1:
     for gate,lim in [('own',cut),('one',1.),('two',2.)]:
      rr=abs(r[te]);n=rr<=lim
      thresholds.append([method,gate,lim,sum(n),np.median(rr+lim),np.quantile(rr+lim,.9),np.mean(n&(rr+lim<2)),np.mean(n&(rr+lim<4))])
 write('carry',errors,'method distance policy phase runs mae median_abs p90 cutoff bg above2 above4')
 write('retention',life,'method distance policy scenario amp runs minimum mean maximum bg new both bg2 new2 both2 bg1 new1 both1')
 write('spatial',witness,'method distance policy phase gate stratum amp covered total mae median_abs bg2 new2 both2 bg1 new1 both1')
 write('sensitivity',sensitivity,'phase gate cutoff single_probe runs original_pass changed removed admitted')
 write('support',gates,'distance phase gate scope cutoff runs supported fraction')
 write('resolution',thresholds,'method rule cutoff quiet lower50 lower90 both2 both4')
 print('COMPLETE',q1,q2)
if __name__=='__main__':main()
