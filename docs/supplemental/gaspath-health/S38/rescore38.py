from separate38 import *
from score38 import chances
def main():
 a,begin,rank=arrays();p=a['p'];s=a['i'];ix=np.flatnonzero((s>=48)&(p==2))
 rows=[];checks=[];stress=[];pairs=[]
 rng=np.random.default_rng(3802);boot=((rng.integers(30,size=(5000,10,1))+np.arange(3))%30).reshape(5000,30)
 result={}
 # Independent CPU least squares reconstruction for four static comparisons.
 coef=init(a,begin,rank,28)[1];x=statics(a)
 for card in (0,1):
  with np.load(R/f'add{card}.npz') as pred:
   for name in pred.files:
    key=('random_' if card else '')+name
    c=pred[name]
    for ref in ('previous','current'):
     diff=errors(c,begin,rank,ix,ref)
     z=means(abs(diff),rank[ix]);v=means(abs(diff[a['move'][ix]]),rank[ix[a['move'][ix]]])
     result[key,ref]=z
     rows.append([key,ref,*z.mean(0),*v.mean(0)])
     if not name.endswith('_on'):
      checks.append([key,ref,*chances(c[:,0],begin,rank,s,p,ref)])
 for base in labels:
  for branch in ['none','history','native','middle','isolated','combo']:
   k=base+'_'+branch
   for ref in ['current','previous']:
    for cmp in set([base+'_none',base+'_native',base+'_outside','linear_none','quadratic_none']):
     if cmp==k:continue
     z=result[k,ref]-result[cmp,ref]
     for col,v in enumerate('TNP'):
      pairs.append([k,cmp,ref,v,sum(z[:,col]<0),z[:,col].mean(),*np.quantile(z[boot,col].mean(1),[.025,.975])])
 # Joint offsets use the early 13-segment conditional slope; this is an algebraic
 # stress test and is not a separate test set or an engine simulation.
 early=init(a,begin,rank,13)[1][2][-1]
 for amp in [.1,.2]:
  for sign in [-1,1]:
   change=early*amp*sign
   for j,u in enumerate(statics(a,amp*sign)):
    hd=(u[ix]-x[j][ix])@coef[j]
    rem=change-hd
    stress.append([labels[j],amp*sign,*change,*means(rem,rank[ix]).mean(0)])
 table('split',rows,'method reference T N P moving_T moving_N moving_P')
 table('split_alarm',checks,'method reference limit windows count pooled segment shift1 shift2 shift5')
 table('split_pair',sorted(pairs),'method comparator reference target better delta lower upper')
 table('stress',stress,'method angle change_T change_N change_P retained_T retained_N retained_P')
if __name__=='__main__':main()
