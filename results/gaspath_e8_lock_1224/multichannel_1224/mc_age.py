"""t10 age negative control. Replicates age_1224/conclude.py flight-level adjusted
Spearman (early stage, median score, end variant): residualize score & degradation
severity T against B=[1,age,age^2,cycle,cycle^2], then Spearman. Family median over
test units. Arms a/b/c/d + e1(joint both frozen reference). Lower |adjusted| on healthy
= less age confounding; more negative early adjusted replicates joint -.177/external -.290.
"""
from measures import *
from scipy.stats import spearmanr
import json
J=Path('../joint_1224')
def build(f):
 u,v,t,d,y,s=data(f)
 A=np.load(base/(f+'.npz'))['info'];ix=A[:,5]>=187;tr=A[:,0]==0
 keep=u[:,5]>=187
 u,v,t,d,y,s=[g[keep] for g in [u,v,t,d,y,s]]
 assert np.array_equal(A[ix&(A[:,0]!=0)],u)
 T=np.load(J/(f+'.truth.npy'))[ix&~tr]
 T=-T[:,np.ptp(T[v],0)>0].mean(1)
 uid=u[:,1];cy=u[:,2];ref=cy<=5
 a=np.r_[0,np.flatnonzero((np.diff(uid)!=0)|(np.diff(cy)!=0))+1];b=np.r_[a[1:],len(u)]
 lab={(j,c):(n,h) for part,sp,j,c,bb,n,hs,h,el in json.load(open(base/(f+'.json')))}
 dur=np.array([lab[j,c][0] for j,c in zip(uid[a],cy[a])])
 age=np.zeros(len(a))
 for j in np.unique(uid):
  h=uid[a]==j;age[h]=np.cumsum(dur[h])/3600
 return dict(u=u,v=v,t=t,y=y,s=s,uid=uid,cy=cy,ref=ref,a=a,b=b,dur=dur,age=age,T=T,keep=keep)
def flights_score(B,e):
 u,v,t,y,s,uid,cy,ref,a,b,age,T=B['u'],B['v'],B['t'],B['y'],B['s'],B['uid'],B['cy'],B['ref'],B['a'],B['b'],B['age'],B['T']
 valid=v&~ref
 z=robust(e,valid);score=np.abs(z).max(1)
 rows=[]
 for i,(l,r) in enumerate(zip(a,b)):
  if not t[l]:continue
  hours=(s[r-1]+B['dur'][i]-u[r-1,5]-1)/3600 if y[l] else 0
  rows.append([int(uid[l]),int(cy[l]),int(y[l]),hours,age[i],T[l],np.median(score[l:r])])
 return pd.DataFrame(rows,columns='unit cycle deg hours age T median'.split())
def adjusted(sub,col='median'):
 x=sub[col].values;z=sub['T'].values
 if len(x)<4 or np.ptp(x)==0 or np.ptp(z)==0:return np.nan
 age=sub.age.values/sub.age.max();cy=sub.cycle.values/sub.cycle.max()
 Bm=np.stack([np.ones(len(x)),age,age**2,cy,cy**2],1)
 def rem(v):return v-Bm@np.linalg.lstsq(Bm,v,rcond=None)[0]
 return spearmanr(rem(x),rem(z)).statistic
out=[]
for f in ['DS02','DS04']:
 B=build(f)
 for arm in ['a','b','c','d','e1']:
  if arm=='e1':
   orig=np.stack([np.load(J/(f+'.both_'+str(sd)+'.npy'))[B['keep']] for sd in (42,123,789)],1)
  else:
   orig=np.stack([np.load(f+'.'+arm+'_'+str(sd)+'.npy')[B['keep']] for sd in (42,123,789)],1)
  e=orig.mean(1)
  fl=flights_score(B,e)
  for j,sub in fl.groupby('unit'):
   for stage,r in [('all',sub),('early',sub[(sub.deg==0)|(sub.hours<=10)]),('healthy',sub[sub.deg==0])]:
    out.append([f,arm,int(j),stage,len(r),adjusted(r)])
df=pd.DataFrame(out,columns='family arm unit stage n adjusted'.split())
df.to_csv('mc_age_unit.csv',index=False)
med=df.groupby(['family','arm','stage']).adjusted.median().unstack()
print('=== age-adjusted Spearman (median over test units; early stage replicates joint -.177) ===')
print(med.round(4).to_string())
print('AGE_DONE')