from measures import *
rows=[]
for f in sys.argv[2:]:
 parts=data(f);close=np.load('../verify_4330039/'+f+'.range.npz')['strength']==0
 for k in ['base','q','c','both','full-zero','full-scale','jointReg']:
  if k=='jointReg':arr=[np.load('../verify_4330039/'+f+'.jointReg.npy')]
  else:arr=[np.load(('../stage5_1224/' if k.startswith('full') else '')+f+'.'+k+'_'+str(i)+'.npy') for i in [42,123,789]]
  for seed,e in zip(([42,123,789,0] if len(arr)>1 else [0]),(arr+[np.mean(arr,0)] if len(arr)>1 else arr)):
   assert np.isfinite(e).all()
   rows.extend([[seed]+row for row in score(f,k,e,parts,close)])
df=pd.DataFrame(rows,columns='seed family model unit err dynerr lowerr nearerr auc dynauc earlyauc fpr dynfpr early_tpr alarms fp100 earlyhit by10 by20 hit hours thr healthy_n'.split())
for h in [10,20]:df['clean'+str(h)]=df['by'+str(h)]*(df.alarms==0)
df.to_csv(sys.argv[1]+'_unit.csv',index=False)
df['type']=np.where(df.seed==0,'ensemble','mean')
m=df.groupby(['family','model','type']).mean(numeric_only=True)
m.to_csv(sys.argv[1]+'.csv')
print(m.xs('mean',level=2)[['dynerr','earlyauc','fp100','by10','clean10']].round(5).to_string())
