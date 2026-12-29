"""One attribution. Reverse the fixed two-block test in physical units. No fitting or threshold search."""
from score45 import *
def calc(r,groups,lim):
 a,b=lim;B=a*b
 F=flags(r,lim).any(1)
 w=weights(groups)
 base=criteria(r,lim)
 assert np.isclose(w@F,w@base[:,4])
 rows=[];ref=[]
 for k,q in enumerate([np.ones(2),np.array([72.5,88.5])/96]):
  M=np.stack([((B-s*r)/q[:,None]).max(1) for s in (-1,1)],axis=1)
  active=(M<amp)&(~F[:,None,None])
  assert np.array_equal(active.mean(1),base[:,8+3*k:11+3*k])
  quiet=~F
  wq=(w*quiet).repeat(2)*.5
  assert wq.sum()>0
  wq/=wq.sum()
  for j in range(3):
   threshold=M[:,:,j].reshape(-1)
   assert np.all(threshold[wq>0]>=-1.e-8)
   quant=np.quantile(threshold,[.1,.5,.9],method='inverted_cdf',weights=wq)
   win=active[:,:,j]
   one=w@(win.sum(1)==1)
   both=w@win.all(1)
   if B[j]>=min(q)*amp[j]:assert both==0
   rows.append([('constant','ramp')[k],'NPT'[j],amp[j],B[j],B[j]/min(q),*quant,1-wq[threshold>=amp[j]].sum(),w@win.mean(1),one,both])
 return w@base,rows
def main():
 guard=lock('boundary')
 d=data();g=d['g'];c=d['p']==1
 models={name:R0[0] for name,R0 in bunch(d) if name in ('none','raw_pre','split_pre','split_rand')}
 thresholds={k:rate(r[c],g[c]) for k,r in models.items()}
 cross=[];bounds=[];diff=[]
 for phase,sub,j in subsets(d):
  if sub not in ('active','all','net','small'):continue
  scores={}
  for name,r in models.items():
   for origin,lim in thresholds.items():
    if name!=origin and {name,origin}!={'none','split_pre'}:continue
    v,rows=calc(r[j],g[j],lim)
    if name==origin:
     bounds.extend([[phase,sub,name,*row] for row in rows])
    else:
     cal=weights(g[c])@flags(r[c],lim).any(1)
     cross.append([phase,sub,name,origin,cal,*v[4:]])
    scores[name,origin]=v
  n='none';s='split_pre'
  for i,key in enumerate(cols[4:],4):
   a,b,f,t=[scores[k][i] for k in [(n,n),(s,n),(n,s),(s,s)]]
   diff.append([phase,sub,key,a,b,f,t,t-a,b-a,t-b,t-f,f-a])
 write('boundary',bounds,'phase subset method shape channel amplitude bound flat_residual q10 q50 q90 quiet_hit hit one_direction both_directions')
 write('swap',cross,'phase subset method limit_source calibration '+' '.join(cols[4:]))
 write('decomposition',diff,'phase subset metric none fixed_none fixed_split split_pre total residual_first bound_second residual_second bound_first')
 print('boundary',len(bounds),len(diff))
if __name__=='__main__':main()
