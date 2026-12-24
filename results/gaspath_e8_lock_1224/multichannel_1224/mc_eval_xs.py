from measures import *
ARMS=['a','b2','c2','d2','e1']; SEEDS=[42,123,789]
COLS='family tag unit err dynerr lowerr nearerr auc dynauc earlyauc lateauc e02auc e03auc fpr dynfpr early_tpr alarms fp100 earlyhit by10 by20 hit hours thr healthy_n'.split()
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
rows=[]
for f in ['DS02','DS04']:
 parts=data(f);close=np.load('../verify_4330039/'+f+'.range.npz')['strength']==0
 for arm in ARMS:
  arr=[]
  for seed in SEEDS:
   p=(f+'.'+arm+'_'+str(seed)+'.npy') if arm!='e1' else ('../joint_1224/'+f+'.both_'+str(seed)+'.npy')
   e=np.load(p);arr.append(e);rows.extend([[seed]+r for r in score_ext(f,arm,e,parts,close)])
  rows.extend([[0]+r for r in score_ext(f,arm,np.mean(arr,0),parts,close)])
df=pd.DataFrame(rows,columns=['seed']+COLS)
for h in [10,20]:df['clean'+str(h)]=df['by'+str(h)]*(df.alarms==0)
df.to_csv('mc_unit_xs.csv',index=False);df['type']=np.where(df.seed==0,'ensemble','mean')
m=df.groupby(['family','tag','type']).mean(numeric_only=True);m.to_csv('mc_methods_xs.csv')
print('=== X_s-only arms (mean) ===')
print(m.xs('mean',level=2)[['err','dynerr','earlyauc','lateauc','auc','fp100','by10','clean10']].round(4).to_string())
print('XS_DONE')