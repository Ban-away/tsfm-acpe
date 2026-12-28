"""Post-hoc mechanism check. Change the section statistic and/or calibration budget at fixed support."""
from slow24 import *
def section(r,center):
 u=med(r)
 if center=='mean':u[...,0]=r.mean(-1)
 if center=='trim':u[...,0]=np.sort(r,axis=-1)[...,1:-1].mean(-1)
 x=u[...,1:,:];y=u[...,:-1,:]
 return np.sign(x)*np.minimum(abs(x),abs(y))*(x*y>0)
def main():
 guard=lock('split')
 a,j,prior,e,weights=build()
 g=a['grp'][j];f=a['period'][j];age=a['step'][j]
 valid=age>=51;c=valid&(f==1);b=valid&(f==2)
 tr=np.load(S/'trials.npz');spec=tr['a']
 take=np.flatnonzero(spec[:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==s) for s in take]);idx=np.searchsorted(j,tr['j'][ii])
 loc=np.column_stack([idx[:,0]-1,idx]);sg=spec[take,3]
 assert (g[loc]==sg[:,None]).all() and (np.diff(loc)==1).all() and b[idx].all()
 p=tr['p'][ii];rows=[];rec={};comparison=[]
 for name in ['bounded','weighted20','tiny','fixed']:
  w=weights[name];r=e[j]-np.einsum('ij,ijk->ik',w,e[prior])
  gain=np.pad(p[:,:,-1]-np.einsum('ijk,ijk->ij',p[:,:,:-1],w[idx]),((0,0),(1,0)))
  for center in ['mean','trim','median']:
   z=np.zeros((len(j),9));z[1:]=section(r,center)
   u=abs(z[c]);gc=g[c]
   scales=np.array([quantile(x,gc,.90) for x in u.T])
   joint=scales*quantile((u/scales).max(1),gc,.99)
   split=scales*quantile((u[:,1:]/scales[1:]).max(1),gc,.995)
   split[0]=quantile(u[:,0],gc,.995)
   solo=np.r_[quantile(u[:,0],gc,.99),np.repeat(np.inf,8)]
   rules=[('joint',joint),('split',split),('solo',solo)]
   box={}
   for rule,cuts in rules:
    raw=(abs(z)>cuts).any(-1)
    bg=meanby(raw[b],g[b]);rec[name,center,rule,'bg']=bg
    box[rule]=[meanby(raw[c],gc).mean(),bg.mean(),(bg>0).sum(),cuts[0],np.median(cuts[1:]) if rule!='solo' else 0]
   for cat in ['common','single']:
    hits={q:[] for q,t in rules};errors={q:[] for q,t in rules}
    for sensor in range(8 if cat=='single' else 1):
     v=np.ones(8) if cat=='common' else np.eye(8)[sensor]
     target=0 if cat=='common' else sensor+1
     for sign in (-1,1):
      t=section(r[loc]+sign*2*gain[:,:,None]*v,center)[:,144:288]
      for rule,cuts in rules:
       clean=~(abs(z[idx[:,144:288]])>cuts).any(-1)
       on=abs(t)>cuts
       right=(sign*t[...,target]>cuts[target])&(on.sum(-1)==1)&clean
       hits[rule].append(right.mean(1))
       wrong=(on[...,0] if cat=='single' else on[...,1:].any(-1))&clean
       errors[rule].append(wrong.mean(1))
    for rule,cuts in rules:
     h=meanby(np.mean(hits[rule],0),sg);wrong=meanby(np.mean(errors[rule],0),sg)
     rec[name,center,rule,cat]=h;box[rule].extend([h.mean(),wrong.mean()])
   for rule,cuts in rules:
    rows.append([name,center,rule,len(ii),len(set(sg)),*box[rule]])
  print(name,flush=True)
 for (name,center,rule,key),v in rec.items():
  if name!='bounded' or rule!='split' or center!='mean':continue
  for ref,m,k in [('bounded','median','joint'),('bounded','mean','joint'),('bounded','median','split'),('weighted20','mean','split'),('tiny','mean','split'),('fixed','mean','split')]:
   comparison.append([key,ref,m,k,*ci(v,rec[ref,m,k,key])])
 write('split_effect',rows,'method center rule replays groups calibration background flagged_groups section_cut median_local_cut common cross_local single cross_common')
 write('split_gain',comparison,'metric ref center rule groups lower current comparator difference low high')
 print('COMPLETE')
if __name__=='__main__':main()
