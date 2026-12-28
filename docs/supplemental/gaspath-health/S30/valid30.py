"""Sequential replay, anchor contamination, stress beyond a single pulse."""
from replay30 import *
from thermal30 import extension
from itertools import chain
def scan(x):
 s=np.stack([(np.median(x[:,k:],axis=1)-np.median(x[:,:k],axis=1))*np.sqrt(k*(48-k))/24 for k in range(6,43)],axis=1)
 return s[np.arange(len(x)),abs(s).argmax(1)]
def qualify(d):
 j,p,ref,gid=index(d);scores=abs(scan(d['r'][ref]));f=d['period'][ref[:,0]]
 cut=np.quantile(scores[f==0],.95,method='higher')
 assert abs(cut-1.220734961)<1.e-8 and sum((scores>cut)&(f==2))==3
 return (scores<=cut)[gid],cut
def anchor(d,x):
 keep,threshold=qualify(d)
 j,p,ref,gid=index(d);f=d['period'];a=d['step'];q=np.load('runs/sec_v5/base.npz')['q'][d['ids']]
 k=int(np.load('runs/s18_codex/focused_seconds.npz')['anchor'])
 z=d['case'];start=np.where(z)[0][0];ix=ref[gid[start]]
 assert z[ix].all() and q[ix[0]]<=k<=q[ix[-1]] and not keep[start]
 left=ix[q[ix]<k];right=ix[q[ix]-29>=k]
 later=np.flatnonzero(z&(a>=48));r=d['r'];temp=d['temp']
 # Directly reconstruct auxiliary measurements using nominal units and source headers.
 import json
 V=Path('runs/minute_v1');key=json.load(open(V/'fields.json'))
 src=np.memmap(V/'minute.dat',dtype='float64',mode='r').reshape(-1,len(key))
 order=np.argsort(src[:,0]);u=order[q[z,None]+np.arange(-29,1)]
 def field(i):return src[u,key.index('P%d_mean'%i)]
 assert np.allclose(field(155).mean(1),d['Z'][z,0])
 assert max(np.max(abs(field(col).mean(1)-temp[z,n])) for n,col in enumerate((220,221,222,223,224,227,228,229)))<1.e-6
 delta=np.column_stack([field(262).mean(1),field(60).mean(1)*1000,field(155).mean(1),temp[z].mean(1)])
 l=left-start;b=right-start
 case=[]
 for name,m in [('early',left),('late',right),('start12',ix[:24]),('end12',ix[24:]),('all',ix)]:
  case.append([name,len(m),len(later),np.median(r[later]-r[m].mean()),np.median(d['Y'][later]-d['Y'][m].mean())])
 write('anchor_case',case,'reference points compare median_adjusted median_unadjusted')
 v=temp[right].mean(0)-temp[left].mean(0)
 write('anchor_check',[[len(left),len(right),q[ix[0]]-k,q[ix[-1]]-k,q[later[0]]-k,*list(delta[b].mean(0)-delta[l].mean(0)),v.min(),v.max(),int(sum(v<0)),threshold,abs(scan(r[ix][None])[0])]],'before after first_end_min final_end_min first_score_min speed pressure power temperature lowest highest decreasing cut scan')
 rows=[]
 for period in (0,1,2):
  b=(f==period)&(a>=49)
  rows.append([period,len(set(d['grp'][b])),sum(b),len(set(d['grp'][b&keep])),sum(b&keep),sum(b&~keep&~z)])
 write('admission',rows,'fold runs points supported supported_points unresolved_outside_case')
 return keep[x.j]
def validate(d,x,b,w,y,fast):
 j=x.j
 # Iterate by step across all segments without sharing state.
 fortrial=[];allmax=0.
 origin=np.arange(len(j))-d['step'][j]+48
 ids=np.flatnonzero(d['step'][j]==48)
 status=np.zeros(len(ids))
 for t in range(int(max(d['step'][j]))-47):
  u=ids+t;v=np.flatnonzero(u<len(j));v=v[origin[u[v]]==ids[v]]
  i=u[v];old=d['err'][j[i,None]+np.arange(-48,0)]
  actual=d['err'][j[i]]-b[i]-(w[i]*old).sum(1)
  allmax=max(allmax,abs(actual-y[i]).max(),abs(actual-status[v]-fast[i]).max())
  status[v]+=.25*(actual-status[v])
 assert allmax<1.e-7
 ii,g,prof,old=x.rows[72]
 f0=y-fast;N,H=ii.shape
 peak=0.;tail=0.;hits=0
 for sg in (-1,1):
  amp=sg*2;v=d['err'][x.j[ii[:,0],None]+np.arange(-48,0)].copy()
  level=f0[ii[:,0]].copy();res=[];trk=[]
  for t in range(H):
   z=ii[:,t];obs=d['err'][x.j[z]]+amp*prof[t]
   e=obs-b[z]-(w[z]*v).sum(1)
   res.append(e);trk.append(e-level)
   level+=.25*(e-level);v=np.column_stack([v[:,1:],obs])
  rz=np.array(res).T;fv=np.array(trk).T
  diff=amp*(prof-(w[ii]*old[None]).sum(2))
  peak=max(peak,abs(rz-y[ii]-diff).max());tail=max(tail,abs(fv-fast[ii]-innovation(diff)).max())
  true=consecutive(rz,y[ii[:,0]-1])
  expected=consecutive(y[ii]+diff,y[ii[:,0]-1])
  cut=x.cutoff(x.score(y))
  hits+=np.sum((abs(true)>cut)!=(abs(expected)>cut))
 assert peak<1.e-7 and tail<1.e-7 and hits==0
 return [len(j),N,H,allmax,peak,tail,hits]
def main():
 lock=guard('valid');d=data();x=Design(d);keep=anchor(d,x);j=x.j;g=x.grp
 rows=[];trial=[];checks=[];shapes=[];pollute=[];occ=[];cases=[]
 for name,b,w in chain(methods(d,j),extension(d,j)):
  if name not in ('split','odd','odd_only','old_strict','fixed','rolling','old_bounded','dridge','old_zeroKernel','free','oldbound'):continue
  y=x.raw(b,w);fast=track(y,g);z=x.score(y);cut=x.cutoff(z)
  checks.append([name,*validate(d,x,b,w,y,fast)])
  for rule,k in [('all',x.l),('stable',x.l&keep),('flagged',x.l&~keep),('other',x.l&~keep&~x.event)]:
   u=by(np.column_stack([abs(y[k]),abs(fast[k]),abs(z[k])>cut]),g[k])
   occ.append([name,rule,sum(k),len(u),*u.mean(0),np.mean(abs(z[k])>cut),*ci(u[:,2])])
  for h in (0,24,72,168):
   result,_=x.experiment(z,y,w,h,2.,cut)
   gg=x.rows[h][1];ok=np.isin(np.unique(gg),g[keep])
   rows.append([name,h,len(gg),len(result),sum(ok),*result[ok].mean(0)[[2,3,4,7]]])
  for t0 in [0,24,48]:
   wave=2.*(d['step']>=t0)
   _,_,ref,gid=index(d)
   r=wave-wave[ref].mean(1)[gid]
   eff=r[j]-(w*r[x.prev]).sum(1)
   ix=x.l&(d['step'][j]>=96)
   mu=by(eff[ix]/2,g[ix])
   assert abs(eff).max()<1.e-8 if t0==0 else True
   pollute.append([name,t0/2,sum(ix),len(mu),mu.min(),mu.mean(),mu.max()])
  if name not in ('split','odd','old_strict','oldbound'):continue
  for cap in (0.,.4,.2):
   u=w.copy()
   if cap:u*=np.minimum(1,cap/np.abs(w).sum(1).clip(1.e-9))[:,None]
   y=x.raw(b,u);z=x.score(y);cut=x.cutoff(z)
   resp,_=x.experiment(z,y,u,72,2.,cut)
   ix=x.l;gg=g[ix]
   v=u[ix];h=np.c_[v[:,::-1].cumsum(1),np.zeros(len(v))]
   span=np.ptp(h,axis=1);absolute=np.abs(v).sum(1)
   # Delta chosen after viewing the weights for the upper-bound check only.
   worst=(v*np.sign(v)).sum(1)
   assert abs(worst-absolute).max()<1.e-9
   assert abs(v.sum(1)).max()<1.e-5
   trial.append([name,cap,span.max(),absolute.max(),by(absolute>.20001,gg).mean(),by(abs(y[ix]),gg).mean(),by(abs(z[ix])>cut,gg).mean(),*resp.mean(0)[[2,3,4,7]]])
   for half in [2,6,12]:
    a=d['step']-96;delta=np.where((a>=0)&(a<144),np.where((a//half)%2==0,2.,-2.),0.)
    effect=(u*delta[x.prev]).sum(1)
    active=ix&(a[j]>=0)&(a[j]<144);after=ix&(a[j]>=144)&(a[j]<192)
    if cap:assert abs(effect[ix]).max()<=2*cap+1.e-6
    shapes.append([name,cap,half/2,abs(effect[active]).max(),np.quantile(abs(effect[active]),.95),abs(effect[after]).max(),by((abs(x.score(y+delta[j]-effect)[after])>cut)&(abs(z[after])<=cut),g[after]).mean()])
 write('sequential',checks,'method points trials length raw_error protected_error tracking_error confirmation_change')
 write('quality',occ,'method group points runs mae tracking background pooled_bg low high')
 write('quality_response',rows,'method hours trials groups supported end plateau both reverse')
 write('contamination',pollute,'method onset_h points groups min mean max')
 write('caps',trial,'method cap span l1 risk mae background end plateau both reverse')
 write('pulses',shapes,'method cap half_hours peak p95 after_peak new_after')
 print('COMPLETE validity')
if __name__=='__main__':main()
