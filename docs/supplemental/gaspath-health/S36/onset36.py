from common36 import *
from alarm36 import groups,limit
def q(z,w,p):
 k=np.argsort(z);return z[k[np.searchsorted(w[k].cumsum(),p-1e-12)]]
def main():
 h=lock('onset')
 d=data();c=d['p']==1;g=d['g'];w=weights(g[c])
 s=np.load(R/'scales.npz')['condition']
 a=d['y']-np.load(R/'physical.npz')['state']
 b=np.load(R/'previous.npz')['residual']
 r=a/s;v=(a-b)/s;z=np.c_[r,v]
 lim,j0=limit(r[c],g[c]);cut=q(abs(r[c]/lim).max(1),w,.992)
 ct=q(abs(v[c,2]),w,.998)
 both,j1=limit(z[c],g[c])
 rows=[];contrast=[]
 old=pd.read_csv(D/'local.csv')
 for key in ['level','joint','reserve']:
  if key=='joint':
   o=abs(z/both).max(1)>j1
  else:o=abs(r/lim).max(1)>(j0 if key=='level' else cut)
  bad=abs(v[:,2])>ct if key=='reserve' else np.zeros_like(o)
  if key=='reserve':assert w@o[c]<=.00800001 and w@bad[c]<=.00200001
  bg=bad|o
  assert w@bg[c]<=.01000001
  def hit(main,early,k):
   out=[]
   for sign in (-1,1):
    amp=[20.,5.,1.][k]
    u=sign*r[:,k]+main*amp/s[:,k]
    delta=sign*v[:,k]+(main-early)*amp/s[:,k]
    if key=='level':y=u/lim[k]>j0
    elif key=='joint':y=(u/both[k]>j1)|(delta/both[k+3]>j1)
    else:y=(u/lim[k]>cut)|((k==2)&(delta>ct))
    out.append(y&~bg)
   return np.mean(out,0)
  steps=[hit(1.,0.,k) for k in [0,1]]
  # Offset measured from beginning of the last block. Early block starts at -16.
  times=[-16,-12,-8,-4,0,4,8,12]
  probes=[hit(1-max(i,0)/16,max(-i,0)/16,2) for i in times]
  ramp=hit(88/96,72/96,2)
  vals=np.column_stack([bg,*steps,*probes,ramp,o,bad])
  if key=='level':base=vals
  for phase,sub,j in groups(d):
   gg=g[j];y=by(vals[j],gg)
   rows.append([key,phase,sub,len(gg),len(y),*y.mean(0)])
   if key!='reserve':
    z0=old[(old.method==key)&(old.rule=='condition')&(old.phase==phase)&(old.subset==sub)]
    assert np.allclose(y.mean(0)[[0,1,2,3,7,11]],z0[['bg','step_N','step_P','hold_T','step_T','ramp_T']].to_numpy()[0],atol=1e-9,rtol=0)
   else:
    v0=by(vals[j]-base[j],gg)
    ids=np.random.default_rng(202639).integers(len(y),size=(5000,len(y)))
    for col,label in [(0,'bg'),(3,'hold'),(5,'early8'),(7,'step'),(9,'late8'),(11,'ramp')]:
     contrast.append([phase,sub,label,v0[:,col].mean(),*np.quantile(v0[:,col][ids].mean(1),[.025,.975])])
 write('onset',rows,'method phase subset windows groups bg speed pressure early16 early12 early8 early4 step late4 late8 late12 ramp original auxiliary')
 write('onset_pair',contrast,'phase subset metric delta low high')
 print('ok')
if __name__=='__main__':main()
