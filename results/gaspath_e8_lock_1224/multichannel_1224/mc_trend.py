"""t10 exploratory arm f: causal cumulative-mean trend score (within-flight accumulator
of robust-normalized residual) vs instantaneous score. Tests whether accumulating a small
persistent early shift improves early separability. Eval-side only, no retraining.
Threshold/normalization from healthy val only. Pre-specified, reported as exploratory.
"""
from measures import *
ARMS=['a','b','c','d','e1']; SEEDS=[42,123,789]
def trend_score(e,va,u):
 z=robust(e,va)  # (N,5) robust-normalized
 s=np.zeros(len(e))
 # causal cumulative mean within each flight (unit,cycle)
 uid=u[:,1];cy=u[:,2]
 bounds=np.r_[0,np.flatnonzero((np.diff(uid)!=0)|(np.diff(cy)!=0))+1,len(e)]
 for l,r in zip(bounds[:-1],bounds[1:]):
  cm=z[l:r].cumsum(0)/np.arange(1,r-l+1)[:,None]
  s[l:r]=np.abs(cm).max(1)
 return s
rows=[]
for f in ['DS02','DS04']:
 u,va,te,dyn,y,secs=data(f)
 for arm in ARMS:
  if arm=='e1':arr=[np.load('../joint_1224/'+f+'.both_'+str(sd)+'.npy') for sd in SEEDS]
  else:arr=[np.load(f+'.'+arm+'_'+str(sd)+'.npy') for sd in SEEDS]
  e=np.mean(arr,0)
  s_inst=np.abs(robust(e,va)).max(1)
  s_tr=trend_score(e,va,u)
  for j,g,q,a,d,early,ts in windows(u,va,te,dyn,y,secs):
   h=~a;late=a&(u[g,4]>=.1)
   rows.append([f,arm,j,auc(s_inst[g][h],s_inst[g][early]),auc(s_tr[g][h],s_tr[g][early]),
     auc(s_inst[g][h],s_inst[g][late]),auc(s_tr[g][h],s_tr[g][late]),auc(s_inst[g][h],s_inst[g][a]),auc(s_tr[g][h],s_tr[g][a])])
df=pd.DataFrame(rows,columns='family arm unit early_inst early_trend late_inst late_trend full_inst full_trend'.split())
df.to_csv('mc_trend_unit.csv',index=False)
m=df.groupby(['family','arm']).mean(numeric_only=True)
print('=== exploratory trend (causal cummean) vs instantaneous AUC, ensemble ===')
print(m[['early_inst','early_trend','late_inst','late_trend','full_inst','full_trend']].round(4).to_string())
print('TREND_DONE')