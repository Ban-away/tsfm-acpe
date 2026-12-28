from slow24 import *
def main():
 guard=lock('reference')
 a,j,previous,e,weights=build()
 x=a['dist'];A=a['step'];g=a['grp'][j];f=a['period'][j]
 # First-day anchors fixed before every trial. Compare with an exact one-day lag.
 refs=j[:,None]-A[j,None]+np.arange(48)
 assert (a['grp'][refs]==g[:,None]).all() and (refs<j[:,None]).all()
 distances=np.linalg.norm(x[j,None]-x[refs],axis=-1)
 order=np.argsort(distances,axis=1,kind='stable')[:,:3]
 nearest=np.take_along_axis(refs,order,axis=1)
 third=np.take_along_axis(distances,order,axis=1).max(1)
 tr=np.load(S/'trials.npz');spec=tr['a'];pos=tr['j'];idx=np.searchsorted(j,pos);assert np.array_equal(j[idx],pos)
 assert (pos-a['step'][pos]+47<pos-tr['t']).all()
 # Replaying any additive probe perturbation after the first day shifts all fixed-reference residuals by the full amount.
 bound=weights['bounded'];bcorr=np.einsum('ij,ijk->ik',bound,e[previous])
 p=tr['p'];bg=[];out=[];coverage=[];paired=[];trace={}
 even=np.ones(len(j),bool)
 templates=[
  ('full',e[j],even,p[:,-1]),
  ('bounded',e[j]-bcorr,even,p[:,-1]-np.einsum('ij,ij->i',p[:,:-1],bound[idx])),
  ('near3',e[j]-np.median(e[nearest],1),even,p[:,-1]),
  ('comparable',e[j]-np.median(e[nearest],1),third<=1,p[:,-1]),
  ('first_same',e[j],third<=1,p[:,-1]),
  ('day',e[j]-e[j-48],even,p[:,-1]-p[:,0])]
 for name,r,eligible,response in templates:
  assert (a['grp'][j-48]==g).all()
  st=np.zeros((len(j),9));st[1:]=statistic(r,'two')
  valid=(A[j]>=51);ok=valid&eligible&np.roll(eligible,1)
  c=ok&(f==1);b=ok&(f==2);allb=valid&(f==2)
  assert (g[ok]==np.roll(g,1)[ok]).all()
  for period in (1,2):
   full=valid&(f==period);uu=ok&(f==period)
   coverage.append([name,period,full.sum(),uu.sum(),len(set(g[full])),len(set(g[uu])),meanby(ok[full],g[full]).mean(),uu.sum()/full.sum()])
  for alpha in (.99,.95):
   v=abs(st)
   scale=np.array([quantile(x0,g[c],.90) for x0 in v[c].T])
   cutoff=quantile((v[c]/scale).max(1),g[c],alpha)
   cuts=scale*cutoff
   raw=(v>cuts).any(1)&ok
   covered=meanby(raw[b],g[b]);by=meanby(raw[allb],g[allb])
   clean_case=allb&~a['case'][j]
   source=allb&a['case'][j]
   bg.append([name,alpha,meanby(raw[c],g[c]).mean(),covered.mean(),by.mean(),sum(by>0),meanby(raw[clean_case],g[clean_case]).mean(),raw[source].mean(),cuts[0],np.median(cuts[1:]),*(np.quantile(cuts[1:],[0,1]))])
   for hours in (0,24,72,168):
    take=np.flatnonzero(spec[:,2]==hours)
    ii=np.array([np.flatnonzero(tr['k']==s) for s in take]);j0=idx[ii[:,0]]
    loc=j0[:,None]+np.arange(-1,ii.shape[1])
    assert np.array_equal(loc[:,1:],idx[ii])
    seg=spec[take,3]
    assert (g[loc]==seg[:,None]).all()
    base=r[loc];gain=np.pad(response[ii],((0,0),(1,0)))
    assert np.allclose(statistic(base,'two'),st[idx[ii]])
    start=hours*2;end=start+144
    mask=ok[idx[ii]];flag=raw[idx[ii]]
    for cat in ['common','single']:
     samples=[]
     for sensor in range(8 if cat=='single' else 1):
      delta=np.ones(8) if cat=='common' else np.eye(8)[sensor]
      target=0 if cat=='common' else sensor+1
      for sign in (-1,1):
       q=statistic(base+gain[:,:,None]*sign*2*delta,'two')
       on=abs(q)>cuts
       good=(sign*q[:,:,target]>cuts[target])&(on.sum(2)==1)&~flag&mask
       rev=(-sign*q[:,:,target]>cuts[target])&~flag&mask
       plateau=good[:,start:end];eligible0=mask[:,start:end]
       samples.append(np.stack([eligible0.mean(1),plateau.mean(1),plateau.any(1),(plateau[:,:-1]&plateau[:,1:]).any(1),rev[:,end:].any(1)],1))
     metrics=meanby(np.mean(samples,0),seg)
     out.append([name,alpha,hours,cat,len(ii),len(metrics),*metrics.mean(0)])
     trace[name,alpha,hours,cat]=metrics
  print('processed',name)
 for (name,alpha,hours,cat),m in trace.items():
  if name not in ('comparable','near3','day'):continue
  baseline='first_same' if name=='comparable' else 'full'
  z=trace[baseline,alpha,hours,cat]
  paired.append([name,baseline,alpha,hours,cat,*ci(m[:,1],z[:,1])])
 write('match_coverage',coverage,'method split possible scored groups eligible_groups coverage pooled')
 write('match_bg',bg,'method quantile calibration background_scored background_all flagged_groups exclude_case case_only common_cut local_median local_min local_max')
 write('match_replay',out,'method quantile rise_hours family replays groups coverage plateau_fraction any_fraction repeated_fraction reverse_after')
 write('match_gain',paired,'method ref quantile rise_hours family groups lower current comparator difference low high')
 print('COMPLETE')
if __name__=='__main__':main()
