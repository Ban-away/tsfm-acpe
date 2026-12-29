"""Equal-budget audit conditional on frozen thermal and pressure cutoffs."""
from cross39 import data,solve,extra,evaluation,write,means,q99,mark,score,np,pd,D
def cap(x,other,g):
 _,ii,n=np.unique(g,return_counts=True,return_inverse=True)
 w=1/n[ii]/len(n)
 if w@other>.01+1e-12:return None
 # At least 99% of total mass must be quiet in all channels.
 i=np.flatnonzero(~other);i=i[np.argsort(x[i])]
 j=np.searchsorted(w[i].cumsum(),.99-1e-12)
 if j==len(i):j-=1
 threshold=x[i[j]]
 assert threshold>0 and w@((x>threshold)|other)<.010000001
 return threshold
def main():
 d=data();ix,pr,cal,g=evaluation(d);te=~cal;gc=g[cal];gt=g[te]
 b=d['base'];y=d['Y'];raw=y-b@solve(d,b,y);v=d['v']
 # Independently estimate the partial slope by fitting guide angle to speed and controls.
 beta=solve(d,np.column_stack([b,y[:,1]]),v)[-1,0]
 assert abs(beta-pd.read_csv(D/'association.csv').slope.iloc[0])<1.e-10
 out=[];leave=[];cost=[];modes=[]
 for name,rotor in [('none',None),('now',v),('previous',d['guide'][:,4:34].mean(1))]:
  res=raw.copy()
  if rotor is not None:
   z=extra(d,rotor);coef=solve(d,z,y[:,1])[:,0]
   res[:,1]=y[:,1]-z@coef
  ref=res[pr].mean(1);cur=res[ix]-ref;before=res[ix-1]-ref
  u=score(cur,before)
  if name=='none':fixed=mark(u[cal],gc)
  thermal=(u[:,0]>fixed[0]);pressure=(u[:,2]>fixed[2]);other=thermal|pressure
  def advance(fac,sg):
   incr=20.*sg
   if rotor is None or not fac:return np.full(len(res),incr)
   return incr-(extra(d,rotor+fac*incr*beta)-z)@coef
  offsets={(factor,sign):advance(factor,sign) for factor in (0,1) for sign in (-1,1)}
  def hit(c,flag,fac):
   vals=[]
   for sign in (-1,1):
    add=offsets[fac,sign]
    pos=np.minimum(sign*(cur[te,1]+add[ix[te]]),sign*(before[te,1]+add[ix[te]-1]))
    vals.append(means((pos>c)&(~flag),gt))
   return np.mean(vals,axis=0)
  for rule,op in [('union',other),('speed',np.zeros(len(other),bool))]:
   c=cap(u[cal,1],op[cal],gc)
   if rule=='speed':assert c==q99(u[cal,1],gc)
   if rule=='union' and name=='none':assert abs(c-fixed[1])<1e-7
   bad=op|(u[:,1]>c);flag=bad[te]
   bc=means(bad[cal],gc).mean();bg=means(flag,gt)
   added=hit(c,flag,0);coupled=hit(c,flag,1)
   out.append([name,rule,c,bc,len(gt),flag.sum(),bg.mean(),means(op[te],gt).mean(),means(flag&~op[te],gt).mean(),added.mean(),coupled.mean(),means(abs(cur[te,1]),gt).mean()])
   if rule=='union':
    modes.append(np.c_[bg,added,coupled])
    for label,mask in [('moving',d['move'][ix[te]]),('quiet',~d['move'][ix[te]]),('all',gt>=0)]:
     cost.append([name,label,sum(mask),len(set(gt[mask])),means(abs(cur[te,1])[mask],gt[mask]).mean(),means(flag[mask],gt[mask]).mean()])
   rates=[]
   for k in np.unique(gc):
    sub=cal&(g!=k);thr=cap(u[sub,1],op[sub],g[sub])
    if thr is None:continue
    skip=op[te]|(u[te,1]>thr)
    rates.append([thr,means(skip,gt).mean(),hit(thr,skip,0).mean(),hit(thr,skip,1).mean()])
   limits=np.array(rates)
   leave.append([name,rule,len(limits),*limits.min(0),*limits.max(0)])
 write('budget',out,'model rule limit calibration windows count background other exclusive added linked abs_speed')
 write('drop',leave,'model rule available min_limit min_background min_added min_linked max_limit max_background max_added max_linked')
 write('movement',cost,'model subset windows groups abs_speed background')
 rng=np.random.default_rng(3902)
 boot=((rng.integers(30,size=(5000,10,1))+np.arange(3))%30).reshape(5000,30)
 rows=[]
 for a,b,name in [(1,0,'now_none'),(1,2,'now_previous'),(2,0,'previous_none')]:
  delta=modes[a]-modes[b]
  for j,col in enumerate(['background','added','linked']):
   x=delta[:,j];rows.append([name,col,x.mean(),*np.quantile(x[boot].mean(1),[.025,.975])])
 write('fixed_pair',rows,'pair metric delta lower upper')
if __name__=='__main__':main()
