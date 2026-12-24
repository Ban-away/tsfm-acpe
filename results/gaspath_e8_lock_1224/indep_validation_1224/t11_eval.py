"""t11 evaluation: 9 independent subsets x {c2 current, e8 original} x 3 seeds.
Frozen measures.score (P99 healthy-val, consecutive-3 same-flight, flight reset, 6000/100h),
seed->unit equal weight. Early/late/full AUC + relaxed e02/e03 + detection + time-only age
negative control (healthy-window score vs cumulative operating time Spearman). Skips missing.
"""
from measures import *
from scipy.stats import spearmanr
import json
MC=Path('/root/autodl-tmp/multichannel_1224'); E8=Path('/root/autodl-tmp/e8_1224')
FAMS=['DS01','DS03','DS05','DS06','DS08a','DS08c','HPT','LPCHPC','ALL']; SEEDS=[42,123,789]
COLS='family scheme unit err dynerr lowerr nearerr auc dynauc earlyauc lateauc e02auc e03auc fpr dynfpr early_tpr alarms fp100 earlyhit by10 by20 hit hours thr healthy_n'.split()
def score_ext(f,tag,e,parts,close):
 u,va,te,dyn,y,secs=parts
 s=abs(robust(e,va)).max(1);thr=np.quantile(s[va],.99,method='higher');out=[]
 for j,g,q,a,d,early,ts in windows(*parts):
  h=~a;v=s[g];err=abs(e[g]).mean(1);hits=trigger(v,q,thr);bad=v>thr
  first=ts[hits&a].min()/3600 if (hits&a).any() else np.nan
  late=a&(u[g,4]>=.1);e02=a&(u[g,4]<.2);e03=a&(u[g,4]<.3)
  out.append([f,tag,j,err[h].mean(),err[h&d].mean(),err[h&~d].mean(),err[h&close[g]].mean(),
   auc(v[h],v[a]),auc(v[h&d],v[a&d]),auc(v[h],v[early]),auc(v[h],v[late]),auc(v[h],v[e02]),auc(v[h],v[e03]),
   bad[h].mean(),bad[h&d].mean(),bad[early].mean(),hits[h].sum(),hits[h].mean()*6000,
   int(hits[early].any()),int(first<=10),int(first<=20),int(np.isfinite(first)),first,thr,h.sum()])
 return out
def resid_path(f,sch,s):
 return (MC/f'{f}.c2_{s}.npy') if sch=='c2' else (E8/f'{f}.e8_{s}.npy')
def age_control(f,e,parts):
 # time-only: per test unit, Spearman(score, cumulative operating time) on healthy windows
 u,va,te,dyn,y,secs=parts
 s=abs(robust(e,va)).max(1)
 lab={(j,c):n for part,sp,j,c,b,n,hs,ph,el in json.load(open(labels/(f+'.json')))}
 uid=u[:,1];cy=u[:,2]
 bounds=np.r_[0,np.flatnonzero((np.diff(uid)!=0)|(np.diff(cy)!=0))+1,len(u)]
 age=np.zeros(len(u))
 for l,r in zip(bounds[:-1],bounds[1:]):
  j=int(uid[l]);c=int(cy[l]);dur=lab.get((j,c),0)
  prev=age[l-1] if l>0 and uid[l-1]==j else 0
  age[l:r]=prev+(u[l:r,5]+1)  # cumulative seconds within unit (approx operating time)
 out=[]
 for j in np.unique(uid[te]):
  g=(uid==j)&te; h=g&~y
  if h.sum()>10 and np.ptp(age[h])>0:
   out.append([f,int(j),spearmanr(s[h],age[h]).statistic,int(h.sum())])
 return out
rows=[]; agerows=[]
for f in FAMS:
 parts=data(f);close=np.load('../verify_4330039/'+f+'.range.npz')['strength']==0
 for sch in ['c2','e8']:
  arr=[]
  for s in SEEDS:
   p=resid_path(f,sch,s)
   if not p.exists():continue
   e=np.load(p);assert np.isfinite(e).all();arr.append(e)
   rows.extend([[s]+r for r in score_ext(f,sch,e,parts,close)])
  if len(arr)==3:
   em=np.mean(arr,0)
   rows.extend([[0]+r for r in score_ext(f,sch,em,parts,close)])
   agerows.extend(age_control(f,em,parts))
df=pd.DataFrame(rows,columns=['seed']+COLS)
for h in [10,20]:df['clean'+str(h)]=df['by'+str(h)]*(df.alarms==0)
df.to_csv('indep_unit.csv',index=False);df['type']=np.where(df.seed==0,'ensemble','mean')
m=df.groupby(['family','scheme','type']).mean(numeric_only=True);m.to_csv('indep_methods.csv')
ag=pd.DataFrame(agerows,columns='family unit age_spearman healthy_n'.split());ag.to_csv('indep_age_unit.csv',index=False)
agm=ag.groupby('family').age_spearman.median()
pd.set_option('display.width',220)
show=['err','dynerr','earlyauc','lateauc','auc','fp100','by10','clean10']
print('=== MEAN (seed->unit equal weight) ===')
print(m.xs('mean',level=2)[show].round(4).to_string())
print('=== healthy-window age Spearman (median over units; time-only negative control) ===')
print(agm.round(4).to_string())
print('EVAL_DONE rows',len(df))