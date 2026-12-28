from common31 import *
from fit31 import ci,weight,solve
from recoverfit31 import layout
def readout(s,x,tag):
 # Restore the original fitted linear map from the original within-run normal equations only.
 i0,j0=s['a'],s['b'];use=s['period'][j0]==0;i=i0[use];j=j0[use]
 F=np.load(R/f'rec_{tag}.npz')['features']
 w=weight(s['group'][j]);mu=[];scale=[]
 for u in np.split(F,2,axis=1):
  a=u.astype(float);mu.append(np.average(a[i],axis=0,weights=w))
  scale.append(np.sqrt(w@np.sum((a[j]-a[i])**2,1))*np.sqrt(2.))
 def norm(a):return (a.astype(float)-np.concatenate(mu))/np.repeat(scale,1536)
 X=norm(F);A=(X[j]-X[i])*np.sqrt(w)[:,None]
 coef=A.T@solve(A@A.T+.01*np.eye(len(A)),(s['y'][j]-s['y'][i])*np.sqrt(w),assume_a='pos')
 orig=np.load(R/'recfit.npz')['paired_'+tag];err=np.max(abs(orig-X@coef))
 assert err<1.e-7,err
 out=np.full(len(x['g']),np.nan);sel=x['loc']>=0;out[sel]=orig[x['loc'][sel]]
 for worker in (0,):
  z=np.load(R/f'ctr_{tag}.npz');j=z['ix']
  assert np.isnan(out[j]).all() and len(np.unique(j))==len(j)
  for k in range(0,len(j),1024):
   sl=slice(k,k+1024);out[j[sl]]=norm(z['features'][sl])@coef
 assert np.isfinite(out).all()
 return orig,out,err
def confirm(y):
 prev=np.roll(y,1)
 return np.where(y*prev>0,np.sign(y)*np.minimum(abs(y),abs(prev)),0)
from admit31 import form
def main():
 h=lock('cap')
 s=dict(np.load(R/'short.npz'));x=dict(np.load(R/'extend.npz'));d=dict(np.load(S/'base.npz'))
 g=x['g'];p=x['period'];a=x['step'];cg=g[np.searchsorted(x['q'],x['t'])]
 corrections={'tangent':np.load(R/'earlyfit.npz')['delta']}
 errors=[];controls={}
 for tag in ['plain','random1','random2','random3']:
  _,controls[tag],err=readout(s,x,tag);errors.append([tag,err])
 corrections['plain']=controls['plain'];corrections['random']=np.mean([controls['random'+str(n)] for n in (1,2,3)],0)
 corrections['constant']=np.zeros(len(g));valid=x['loc']>=0
 # The constant model uses the first 64 min after a stop only. For fragments with a single window the same definition applies.
 corrections['constant'][valid]=np.load(R/'recfit.npz')['stop_constant'][x['loc'][valid]]
 corrections['raw']=np.zeros(len(g))
 save('estimates',**corrections)
 run,mask,G,threshold=form(d,x,s,corrections['tangent'])
 ref=x['y'];start=np.flatnonzero(a==0);sel=np.flatnonzero(mask);gg=g[sel];te=p[sel]==2;cal=p[sel]==1
 ii=start[gg,None]+np.arange(2)
 correction={k:delta[sel]-delta[ii].mean(1) for k,delta in corrections.items()}
 prevcorr={k:delta[sel-1]-delta[ii].mean(1) for k,delta in corrections.items()}
 def arrays(t0=0,ramp=0,amp=0):
  ys,flag,_,_=run(t0,ramp,amp)
  pair=lambda v:np.stack([v[sel-1],v[sel]],1)
  day=pair(ys['day']);early=pair(ys['early'])
  result={'day':day,'prefix':pair(ys['prefix'])}
  switch=flag[np.searchsorted(G,gg),None]
  for k in corrections:
   u=early+np.stack([prevcorr['tangent']-prevcorr[k],correction['tangent']-correction[k]],1)
   result['keep_'+k]=np.where(switch,u,day)
   for L in ([.2,.4,.8] if k=='tangent' else [.4]):
    result['limit'+str(int(L*10))+'_'+k]=u+np.clip(day-u,-L,L)
  assert np.max(abs(result['keep_tangent']-pair(ys['keep'])))<1.e-7
  assert np.max(abs(result['keep_raw']-pair(ys['raw'])))<1.e-7
  return result
 def signed(z):return np.where(z[:,0]*z[:,1]>0,np.sign(z[:,1])*np.min(abs(z),1),0)
 orig=arrays();bg=[];stats=[];comp=[];cuts={};support=[]
 table={}
 for key,Y in orig.items():
  statistic=signed(Y);cut=cuts[key]=np.quantile(abs(statistic[cal]),.99,method='higher')
  for tag,k in [('post',te),('excluding',te&(gg!=cg)),('cal',cal)]:
   r=by(np.column_stack([abs(Y[k,1]),abs(statistic[k])>cut,abs(statistic[k])>cuts['day']]),gg[k])
   bg.append([key,tag,k.sum(),len(r),cut,*r.mean(0)])
 for t,ramp in [(0,0),(6,0),(12,0),(18,0),(26,0),(0,12),(6,12),(12,12)]:
  for A in [2.,4.]:
   lo=arrays(t,ramp,-A);hi=arrays(t,ramp,A)
   k=te&(a[sel]*65-65>=(t+ramp)*60);idx=gg[k]
   for key,U in orig.items():
    u=U[k];v=lo[key][k];w=hi[key][k]
    gain=np.stack([u[:,1]-v[:,1],w[:,1]-u[:,1]],1)/A
    if key.startswith('limit'):
     assert gain.min()>-1.e-6 and gain.max()<1.000001
     if t>=6:assert gain.min()>=1-2*(int(key[5])*.1)/A-1.e-6
    pre=signed(u);down=signed(v);up=signed(w)
    for rule,cut in [('cal',cuts[key]),('common',cuts['day'])]:
     quiet=abs(pre)<=cut;ok=np.column_stack([quiet&(down< -cut),quiet&(up>cut)])
     wrong=np.column_stack([quiet&(down>cut),quiet&(up< -cut)])
     metric=np.column_stack([~quiet,ok.mean(1),ok.all(1),wrong.mean(1),gain.mean(1),(gain>1.00001).mean(1)])
     z=by(metric,idx);stats.append([key,t,ramp,A,rule,len(z),cut,*z.mean(0),gain.min(),gain.max()])
     if A==2. and rule=='cal':
      table[key,t,ramp]=z
      if t==12 and not ramp:
       # Strict extra requirement: at least six consecutive newly confirmed outputs and a completely quiet original path.
       values=[]
       for group in np.unique(idx):
        b=idx==group;rows=ok[b]
        full=np.lib.stride_tricks.sliding_window_view(rows,6,axis=0).all(-1).any(0) if len(rows)>=6 else np.array([False,False])
        values.append([quiet[b].all(),full.mean(),quiet[b].all()*full.mean()])
       support.append([key,len(values),*np.mean(values,axis=0)])
 for key in ['keep_tangent','limit4_tangent']:
  for ctrl in ['day','prefix','keep_raw','keep_constant','keep_plain','keep_random','limit4_plain','limit4_random','keep_tangent']:
   if ctrl==key:continue
   for t,ramp in [(6,0),(12,0),(18,0),(6,12)]:
    z=table[key,t,ramp]-table[ctrl,t,ramp]
    for i,metric in enumerate(['background','added','both','wrong','net','amplified']):
     vec=z[:,i];comp.append([key,ctrl,t,ramp,metric,len(vec),sum(vec>1.e-7),vec.mean(),*ci(vec)])
 write('cap_bg',bg,'method cohort windows runs cutoff mae background common_bg')
 write('cap_effect',stats,'method onset_h ramp_h amp rule runs cutoff background added both wrong net amplified minimum maximum')
 write('cap_diff',comp,'method control onset_h ramp_h metric runs higher delta low high')
 write('cap_check',errors,'method error')
 write('cap_sustained',support,'method runs quiet sustained quiet_sustained')
 print('COMPLETE cap')
if __name__=='__main__':main()
