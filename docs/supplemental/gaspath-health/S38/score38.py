from estimate38 import *
def chances(c,begin,rank,i,p,ref):
 # i is the endpoint number in the segment; first eligible pair ends at step 49.
 ix=np.flatnonzero((p>0)&(i>=49))
 curr=errors(c,begin,rank,ix,ref)
 prev=errors(c,begin,rank,ix-1,ref)
 assert np.array_equal(rank[ix],rank[ix-1])
 a=p[ix]==1;b=p[ix]==2
 gc=rank[ix][a];gt=rank[ix][b]
 _,ii,n=np.unique(gc,return_counts=True,return_inverse=True)
 w=1/n[ii]/len(n)
 def score(u,v):return np.maximum(np.minimum(u,v),np.minimum(-u,-v))
 s=score(curr,prev)
 u=s[a];order=np.argsort(u)
 cut=u[order[np.searchsorted(w[order].cumsum(),.99-1e-12)]]
 assert cut>0 and w@(u>cut)<=.010001
 base=s[b]>cut
 out=[cut,len(base),int(base.sum()),base.mean(),means(base,gt).mean()]
 for amp in [1.,2.,5.]:
  h=0.
  for sign in (-1,1):
   # Offset affects every measurement in this segment. Test each segment separately.
   d=amp if ref=='previous' else 0.
   hit=np.minimum(sign*curr[b]+d,sign*prev[b]+d)>cut
   h+=.5*means((~base)&hit,gt).mean()
  out.append(h)
 return out
def main():
 a,begin,rank=arrays();p=a['p'];step=a['i'];after=(step>=48)&(p==2)
 subsets=dict(after=after,active=after&a['move'],first=(p==2)&(step<48))
 table_out=[];paired=[];alarms=[];rng=np.random.default_rng(3802)
 boot=((rng.integers(0,30,size=(5000,10,1))+np.arange(3))%30).reshape(5000,30)
 for mode in ('initial','common','extended'):
  results={}
  for card in (0,1):
   pred=np.load(R/(('extend' if mode=='extended' else 'pred')+str(card)+'.npz'))
   for key in pred.files:
    if key.endswith('_same')!=(mode=='common'):continue
    m=('random_' if card else '')+key.removesuffix('_same')
    c=pred[key];assert c.shape==a['Y'].shape
    for ref in ('previous','current'):
     alarms.append([mode,m,ref,*chances(c[:,0],begin,rank,step,p,ref)])
     for sub,flag in subsets.items():
      if sub=='first' and ref=='current':continue
      ix=np.flatnonzero(flag);z=abs(errors(c,begin,rank,ix,ref))
      v=means(z,rank[ix])
      results[m,ref,sub]=v
      table_out.append([mode,m,ref,sub,len(ix),len(v),*v.mean(0),*z.mean(0)])
  for ref in ('previous','current'):
   for sub in ['after','active']:
    for main in ['middle','native','guide','random_middle']:
     for other in ['history','quadratic','native','product','outside','direct','swap','random_middle','random_native','guide']:
      if other==main:continue
      x=results[main,ref,sub];y=results[other,ref,sub];diff=x-y
      idx=boot if len(diff)==30 else ((rng.integers(len(diff),size=(5000,(len(diff)+2)//3,1))+np.arange(3))%len(diff)).reshape(5000,-1)[:,:len(diff)]
      v=diff[idx].mean(1)
      for k in range(3):
       paired.append([mode,main,other,ref,sub,['T','N','P'][k],len(x),sum(diff[:,k]<0),diff[:,k].mean(),*np.quantile(v[:,k],[.025,.975])])
 table('errors',table_out,'grid method reference sample windows groups T N P pooled_T pooled_N pooled_P')
 table('paired',paired,'grid model comparator reference sample target groups better delta lower upper')
 table('alarms',alarms,'grid method reference limit windows count pooled segment shift1 shift2 shift5')
if __name__=='__main__':main()
