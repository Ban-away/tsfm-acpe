"""Additional descriptive comparison. Post-period rate matching is diagnostic only."""
from alarm26 import *
def main():
 guard=lock('fair')
 a=data();L=dict(np.load(R/'reference.npz'));s=dict(np.load(R/'short.npz'));j=L['j']
 g=a['grp'][j];f=a['period'][j];age=a['step'][j];idx=np.searchsorted(s['i'],j)
 valid=age>=51;c=valid&(f==1);b=valid&(f==2)
 aligned=np.load(R/'aligned.npz')
 meta={'f':aligned['f'],'g':aligned['g'],'power':s['movement']}
 tr=dict(np.load(S/'trials.npz'));sel=np.flatnonzero(tr['a'][:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==k) for k in sel]);P=tr['p'][ii];loc=np.searchsorted(j,tr['j'][ii])
 gain=P[:,:,-1]-np.einsum('ijk,ijk->ij',P[:,:,:-1],L['W'][loc])
 q=loc[:,144:288].ravel();groups=g[q];gain0=gain[:,144:288].ravel();gain1=gain[:,143:287].ravel()
 summary=[];support=[];compare=[];results={};diagnosis=[]
 previous=pd.read_csv(D/'replay.csv')
 variants={k:v for k,v in specs().items() if k in ['joint','plain','linear','prior','swap_short','swap_long']}
 variants['native_transfer']=('power','transport')
 variants['linear_transfer']=('linear','transport')
 variants['native_bounded']=('power','bounded')
 variants['native_simple']=('power','simple')
 # Simple distance-only capped update, S24 weighted20, on identical endpoints.
 from slow24 import build
 _,curr,past,err,wt=build();assert np.array_equal(curr,j)
 L['simple']=err[j]-np.einsum('ij,ijk->ik',wt['weighted20'],err[past])
 sgain=P[:,:,-1]-np.einsum('ijk,ijk->ij',P[:,:,:-1],wt['weighted20'][loc])
 for name,(su,lo) in variants.items():
  scale=normalize(meta,s[su])[idx];dyn=s[su][idx]/scale;d0=quick(dyn)
  v=slow(L[lo]);pr=np.roll(v,1,axis=0);l0=levels(two(v,pr));z=np.column_stack([d0,l0])
  sc=percentile(z[c],g[c]);peak=(z/sc).max(1)
  if lo=='first':gainx=P[:,:,-1]
  else:gainx=sgain if lo=='simple' else gain
  x=gainx[:,144:288].reshape(-1,1);y=gainx[:,143:287].reshape(-1,1)
  scores={}
  for event,probes in [('slow',[0]),('brief',[0]),('single',range(1,9))]:
   candidates=[]
   for probe in probes:
    for sign in (-1,1):
     inc=np.zeros(8)
     if probe:inc[probe-1]=2*sign
     else:inc[:]=2*sign
     dv=slow(inc[None,:])[0]
     old=event=='slow'
     z1=two(v[q]+(x if old else 96/1800)*dv,pr[q]+(y if old else 0)*dv)
     z2=dyn[q]+(0. if old else np.r_[0,0,dv]/scale[q])
     candidates.append(np.stack([(sign*z2[:,:,2+probe]).max(1),sign*z1[:,probe]],axis=1))
   scores[event]=np.stack(candidates,0)
  for label,cut in [('cal',(percentile(peak[c,None],g[c])[0])*sc),
    ('separate',np.r_[percentile((d0/sc[:4]).max(1)[c,None],g[c],.995)[0]*sc[:4],percentile((l0/sc[4:]).max(1)[c,None],g[c],.995)[0]*sc[4:]])]+[('rate%d'%rt,percentile(peak[b,None],g[b],1-rt/100)[0]*sc) for rt in [3,5,7]]:
   flags=(z>cut).any(1);out=[]
   for event,target in scores.items():
    i=int(event=='single');r=((target>cut[[2+i,4+i]]).any(2)&~flags[q]).mean(0)
    seg=by(r,groups);results[name,label,event]=seg;out.append(seg.mean())
    if label=='cal' and name in specs():
     ev='plateau' if event=='slow' else 'pulse'
     ref=previous.query('method==@name and event==@ev and role==@role',local_dict={'name':name,'ev':ev,'role':'single' if i else 'common'})
     assert len(ref)==1 and abs(ref.directional.iloc[0]-seg.mean())<1.e-7
    if label=='cal':
     for tag,m in [('supported',L['r3'][q]<=1),('weak',L['r3'][q]>1),('changing',s['movement'][idx[q]]>=60),('small',s['movement'][idx[q]]<60)]:
      if m.any():support.append([name,event,tag,m.sum(),len(set(groups[m])),by(r[m],groups[m]).mean()])
   summary.append([name,label,by(flags[c],g[c]).mean(),by(flags[b],g[b]).mean(),*out,cut[2],cut[3],cut[4],cut[5]])
   if label=='cal':
    for k,item in enumerate(['speed','pressure','dmean','dlocal','lmean','llocal']):
     hit=z[:,k]>cut[k];cb=b&a['case'][j]
     diagnosis.append([name,item,sum(hit&b),sum(hit&cb),sum(b&hit&((z>cut).sum(1)==1)),by(hit[b],g[b]).mean()])
 for new,base in [('joint','prior'),('joint','linear'),('native_transfer','plain'),('native_transfer','prior'),('native_transfer','linear_transfer'),('native_transfer','native_bounded'),('native_bounded','native_simple')]:
  for label in ('cal','separate','rate3','rate5','rate7'):
   for event in ('slow','brief','single'):
    diff=results[new,label,event]-results[base,label,event]
    compare.append([new,base,label,event,len(diff),sum(diff>0),diff.mean(),*interval(diff)])
 write('fair',summary,'method calibration cal_rate late_rate slow brief single dcommon dlocal lcommon llocal')
 write('fair_gain',compare,'method baseline calibration event groups better difference low high')
 write('exposure',support,'method event stratum points groups directional')
 write('source',diagnosis,'method component hits focus exclusive balanced')
 print('COMPLETE matched')
if __name__=='__main__':main()
