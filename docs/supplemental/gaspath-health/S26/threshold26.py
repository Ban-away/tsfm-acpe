"""Additional same-cut comparison in the common-temperature branch.
Hold all other limits fixed at those of the previous triple + bounded joint comparator.
"""
from alarm26 import *
def main():
 guard=lock('samecut')
 d=data();L=dict(np.load(R/'reference.npz'));s=dict(np.load(R/'short.npz'));j=L['j']
 g=d['grp'][j];f=d['period'][j];age=d['step'][j];idx=np.searchsorted(s['i'],j)
 valid=age>=51;c=valid&(f==1);b=valid&(f==2)
 aligned=np.load(R/'aligned.npz')
 meta={'f':aligned['f'],'g':aligned['g'],'power':s['movement']}
 tr=dict(np.load(S/'trials.npz'));sel=np.flatnonzero(tr['a'][:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==k) for k in sel]);P=tr['p'][ii];loc=np.searchsorted(j,tr['j'][ii])
 gain=P[:,:,-1]-np.einsum('ijk,ijk->ij',P[:,:,:-1],L['W'][loc])
 q=loc[:,144:288].ravel();groups=g[q];x=gain[:,144:288].ravel();y=gain[:,143:287].ravel()
 budget=pd.read_csv(D/'budget.csv').set_index('method')

 u=s['triple'][idx]/normalize(meta,s['triple'])[idx]
 v=slow(L['bounded']);pr=np.roll(v,1,axis=0)
 def budget_of(method):
  y0=slow(L[method])
  z=np.column_stack([quick(u),levels(two(y0,np.roll(y0,1,axis=0)))])
  sc=percentile(z[c],g[c]);return sc*percentile((z/sc).max(1)[c,None],g[c])[0]
 fixed=budget_of('bounded')
 limits={'prior':fixed[4],'swap_short':budget_of('transport')[4]}
 assert all(abs(limits[k]-budget.loc[k,'level_common'])<1e-8 for k in limits)
 other=(quick(u)>fixed[:4]).any(1)|(levels(two(v,pr))[:,1]>fixed[-1])
 results={};rows=[];comp=[]
 for name in ['bounded','transport']:
  l=L[name].mean(1);prev=np.roll(l,1)
  for key in ['prior','swap_short']:
   cutoff=limits[key]
   bg=other|(abs(two(l,prev))>cutoff)
   impact=np.mean([(~bg[q])&(sign*two(l[q]+sign*2*x,prev[q]+sign*2*y)>cutoff) for sign in (-1,1)],0)
   results[name,key]=by(impact,groups)
   rows.append([name,key,cutoff,by(bg[c],g[c]).mean(),by(bg[b],g[b]).mean(),sum(bg[b]),results[name,key].mean()])
 for key in ['prior','swap_short']:
  diff=results['transport',key]-results['bounded',key]
  comp.append([key,len(diff),sum(diff>0),diff.mean(),*interval(diff)])
 prior=pd.read_csv(D/'replay.csv').query("method=='prior' and role=='common' and event=='plateau'").directional.iloc[0]
 assert abs(results['bounded','prior'].mean()-prior)<1e-7
 write('samecut',rows,'method budget cutoff calibration background hits directional')
 write('samecut_gain',comp,'budget groups improved difference low high')
 print('COMPLETE samecut')
if __name__=='__main__':main()
