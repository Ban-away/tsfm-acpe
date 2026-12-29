from base40 import *
def main():
 a=data();f=a['first'];l=a['last'];c=a['c'][:,[0,2]];L=a['limits'][[0,2]];end=a['end']
 rows=[];sp=[];source=[];dist=[];alt=[];sequence=[]
 for phase in (1,2):
  groups=np.flatnonzero(a['p'][f]==phase)
  spells_data=[]
  for j in groups:
   u=f[j];v=l[j];x=c[u+48:v];A=c[u-48:u].mean(0);B=c[u:u+48].mean(0)
   z=x-A;w=x-B;gap=B-A
   assert np.allclose(z,w+gap) and np.all(end[u-48:u]<=end[u]-1800)
   h=signs(z,L);k=signs(w,L)
   over=np.abs(gap)>L
   boundary=(h*gap>L);local=(h*k>0)
   need=(h!=0)&~boundary&~local
   assert np.all((h!=0)==(boundary|local|need))
   spells_data.append((h,k,boundary,local,need,over))
  for i,name in enumerate(('temperature','pressure','either')):
   pick=lambda m:m[:,i] if i<2 else m.any(1)
   flags=[pick(h!=0) for h,*_ in spells_data]
   short=[pick(k!=0) for h,k,*_ in spells_data]
   n=sum(map(len,flags));total=sum(sum(y) for y in flags)
   counts=np.array([y.sum() for y in flags]);rate=np.array([y.mean() for y in flags])
   leave=(sum(rate)-rate)/(len(rate)-1)
   rows.append([phase,name,n,len(rate),total,sum(rate>0),sum(rate>=.5),total/n,rate.mean(),sum(np.sort(counts)[-3:]),max(counts),leave.min(),leave.max()])
   for size in [0,1,3]:
    if name=='either':
     runs=[r for y in flags for r in spells(y,size)]
    else:
     runs=[r for h,*_ in spells_data for sign in (1,-1) for r in spells(h[:,i]==sign,size)]
    lengths=np.array([len(v) for v in runs])
    assert sum(lengths)==total
    sp.append([phase,name,size,len(runs),sum(lengths==1),sum(lengths>=12),sum(lengths[lengths>=12]),sum(lengths>=48),sum(lengths[lengths>=48]),quant(lengths,.5),quant(lengths,1),sum(np.sort(lengths)[-3:])])
   comp=[]
   for h,k,boundary,local,need,over in spells_data:
    a0=pick(h!=0);b0=pick(k!=0);dor=pick(boundary);same=pick(local)
    comp.append([len(a0),a0.sum(),b0.sum(),sum(a0&b0),sum(a0&~b0),sum(b0&~a0),sum(dor&~same),sum(same&~dor),sum(dor&same),sum(a0&~dor&~same),int(over[i] if i<2 else over.any())])
   comp=np.array(comp);z=comp.sum(0)
   assert z[1]==z[6:10].sum()
   source.append([phase,name,*z,*np.mean(comp[:,1:10]/comp[:,:1],0)])
   for unit in ['first_day_after','rest']:
    cut=[y[:47] if unit=='first_day_after' else y[47:] for y in flags]
    cut=[y for y in cut if len(y)]
    dist.append([phase,name,unit,sum(map(len,cut)),len(cut),sum(sum(y) for y in cut),np.mean([y.mean() for y in cut])])
  # Fully separate previous two daily anchors, day 1 and day 2. Reference switch is retrospective.
  eligible=[j for j in groups if f[j]-f[j-1]>=96 and l[j]-f[j]>=96]
  for subset,ids in [('full',groups),('two_days',eligible)]:
   for k in (['previous_tail','current_head','median_tail'] if subset=='full' else ['previous_tail','previous_day2','current_head','current_day2']):
    flags=[];agg=[]
    for j in ids:
     u=f[j];v=l[j];x=c[u+48:v]
     ref={'previous_tail':c[u-48:u].mean(0),'current_head':c[u:u+48].mean(0),'median_tail':np.median(c[u-48:u],axis=0)}.get(k)
     if k=='previous_day2':ref=c[u-96:u-48].mean(0)
     if k=='current_day2':ref=c[u+48:u+96].mean(0)
     if subset=='two_days':x=x[48:]
     if len(x)<2:continue
     b=signs(x-ref,L);flag=(b!=0).any(1)
     orig=signs(x-c[u-48:u].mean(0),L)
     old=(orig!=0).any(1)
     agg.append([len(flag),sum(flag),sum(old&flag),sum(old&~flag),sum(flag&~old)])
     flags.append(flag.mean())
    alt.append([phase,subset,k,len(flags),*np.sum(agg,0),np.mean(flags)])
  for i,name in enumerate(['temperature','pressure']):
   b=np.array([c[f[j]:f[j]+48].mean(0)-c[f[j]-48:f[j]].mean(0) for j in groups])[:,i]
   e=np.array([c[l[j]-48:l[j]].mean(0)-c[f[j]-48:f[j]].mean(0) for j in groups])[:,i]
   z=(abs(b)>L[i]);enough=(l[groups]-f[groups])>=96
   sequence.append([phase,name,len(groups),sum(z),sum(z&enough),sum(z&enough&(e*np.sign(b)>L[i])),sum(z[1:]&z[:-1]&(b[1:]*b[:-1]<0))])
 table('scope',rows,'phase measure positions groups confirmed affected majority pooled equal top3 maximum min_leave max_leave')
 table('spells',sp,'phase measure allowance runs singleton runs12 count12 runs48 count48 median longest top3')
 table('origin',source,'phase measure positions previous local common lost new boundary_only local_only both combined groups_boundary eq_previous eq_local eq_common eq_lost eq_new eq_boundary_only eq_local_only eq_both eq_combined')
 table('age',dist,'phase measure part positions groups count equal')
 table('anchors',alt,'phase sample reference groups positions confirmed shared removed added equal')
 table('ends',sequence,'phase measure groups first_above disjoint above_at_end adjacent_reversal')
if __name__=='__main__':main()
