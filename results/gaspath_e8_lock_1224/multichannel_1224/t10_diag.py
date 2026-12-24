from measures import *
import numpy as np
def agg(f,files):
    parts=data(f);close=np.load('../verify_4330039/'+f+'.range.npz')['strength']==0
    rows=[]
    for e in files:
        rows.extend(score(f,'x',np.load(e),parts,close))
    df=pd.DataFrame(rows,columns='family tag unit err dynerr lowerr nearerr auc dynauc earlyauc fpr dynfpr early_tpr alarms fp100 earlyhit by10 by20 hit hours thr healthy_n'.split())
    df['clean10']=df.by10*(df.alarms==0)
    per=df.groupby('unit').mean(numeric_only=True)
    return per[['err','dynerr','earlyauc','fp100','by10','clean10','alarms']].mean()
for f in ['DS02','DS04']:
    e1=[f'../joint_1224/{f}.both_{s}.npy' for s in [42,123,789]]
    mine=[f'{f}.a_{s}.npy' for s in [42,123,789]]
    print(f,'E1both ',agg(f,e1).round(4).to_dict())
    print(f,'mine_a ',agg(f,mine).round(4).to_dict())