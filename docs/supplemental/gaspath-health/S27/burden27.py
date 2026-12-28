"""Paired mechanism controls. Equal-budget interpolation is descriptive, never used for deployment."""
from eval27 import *
from transfer27 import records
def scores(y,sc,cut,g):
 fire=y>cut;correct=(sc[0]>cut)&(sc[1]<=cut)&~fire[None]
 return by(np.column_stack([fire,correct.mean(0)]),g)
def matched(y,sc,g,rate):
 v=quantile(y,g,1-rate)
 a=scores(y,sc,v,g);z=scores(y,sc,np.nextafter(float(v),-np.inf),g)
 # y is promoted to float64 before selecting the adjacent attainable points.
 lo=a[:,0].mean();hi=z[:,0].mean()
 assert lo<=rate+1e-8 and hi>=rate-1e-8,(lo,rate,hi)
 v0=(rate-lo)/max(1e-15,hi-lo)
 return a*(1-v0)+z*v0
def extrema(res):
 s=np.concatenate([res.max(2),-res.min(2)],-1)
 idx=(np.arange(16)+8)%16
 target=s[np.arange(16),:,idx].copy()
 s[np.arange(16),:,idx]=-np.inf
 return target.astype(float),s.max(-1).astype(float)
def main():
 guard=lock('budget')
 a,e=source();j,idx,c,b,q=evaluation()
 g=a['g'][idx];move=a['power'][idx]>=60
 x,z,v,_,_=records();t=x['t'][v];G=x['g'][v]
 raw=(z['y']-z['power'])[v][:,[1,5],3:]
 ref=pd.read_csv(D/'background.csv').query("stratum=='cal' and rule=='single'").set_index('method')
 sb=pd.read_csv(D/'grid.csv').query("change=='full' and cohort=='all'").set_index('method')
 rows=[];data0={};delta=[]
 chosen=np.isin(np.flatnonzero(b),q)&move[b]
 power=normalize(a,np.load(O/'short.npz')['power'])[idx[b],:,3:]
 for method in ['inside','uniform','constant','outside','blind','peer','fixed','power']:
  alt=method in ['uniform','constant']
  if alt:
   u=np.load(R/'pool'/(method+'.npz'))
   assert np.array_equal(u['ix'],idx[b]) and np.array_equal(u['t'],t)
   cut=quantile(local_scores(e[idx[c]]/u['cal']),g[c])
   assert by(local_scores(e[idx[c]]/u['cal'])>cut,g[c]).mean()<=.0100001
  else:cut=ref.loc[method,'threshold']
  for name,src,grp,sub in [('late',e[idx[b]],g[b],{'late':np.ones(sum(b),bool),'late_move':move[b],'replay_move':chosen}),('grid',raw,G,{'grid':np.ones(len(t),bool)})]:
   change=src[None]+effects(next(scenarios())[1])[:,None]
   if alt:
    sc=u[name];zero=sc[0];shift=sc[1:]
   elif method=='peer':zero=get_scale(src);shift=get_scale(change)
   elif method=='fixed':zero=shift=1.
   elif method=='power':
    if name=='grid':continue
    zero=shift=power
   elif name=='late':
    zero=np.mean([np.load(R/(method+str(seed)+'.npz'))['scale'][idx[b]] for seed in seeds],axis=0)
    shift=zero if method=='blind' else read_replay(method,'ramp20',idx[b]).mean(0)
   else:
    zero=np.empty_like(src);shift=np.empty_like(change,dtype='f')
    for card in range(2):
     o=np.load(R/f'validation_{method}_{card}.npz');assert np.array_equal(o['t'],t[card::2])
     zero[card::2]=o['clean']
     if method!='blind':shift[:,card::2]=o['full']
    if method=='blind':shift=zero
   y=local_scores(src/zero).astype(float);sc=extrema(change/shift)
   for cname,sel in sub.items():
    gg=grp[sel];yy=y[sel];ss=[k[:,sel] for k in sc]
    for budget in ([-1,.01,.03,.05,.10] if cname in ('grid','late_move') else [-1]):
     out=scores(yy,ss,cut,gg) if budget<0 else matched(yy,ss,gg,budget)
     if budget<0 and cname=='grid' and not alt:assert abs(out[:,1].mean()-sb.loc[method,'exact'])<1e-6
     data0[method,cname,budget]=out
     rows.append([method,cname,budget,len(out),len(gg),*out.mean(0),*interval(out[:,1])])
 for (nm,cohort,budget),x in data0.items():
  if nm not in ['inside','uniform']:continue
  for base in (['uniform','peer','blind','outside','fixed'] if nm=='inside' else ['constant','peer']):
   d=x-data0[base,cohort,budget]
   delta.append([nm,base,cohort,budget,len(d),d[:,0].mean(),*interval(d[:,0]),d[:,1].mean(),*interval(d[:,1])])
 write('burden',rows,'method cohort budget groups points background exact low high')
 write('burden_delta',delta,'method baseline cohort budget groups background bg_low bg_high exact low high')
 print('COMPLETE budget')
if __name__=='__main__':main()
