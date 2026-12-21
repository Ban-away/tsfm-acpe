from pathlib import Path
import pandas as pd,numpy as np,hashlib,json
base=Path(__file__).resolve().parent
src=next(Path('D:/Development/paper/data/second').glob('MUSE*'))
folds=[]; summary={}; outputs=[]; desc=[]
for f in sorted(src.glob('[0-4]-*.xlsx')):
    name=f.stem.split('-')[1]
    frame=pd.read_excel(f)
    data=frame.to_numpy(dtype=float)
    assert data.shape==(280,9) and np.isfinite(data).all()
    coef,x,load=data[:,:4],data[:,4:8],data[:,8]
    assert set(load)==set(range(70,101,5)) and not (coef==1).all(1).any()
    # Coefficient distance supplies only the class ID. No coefficient or load is in x.
    dist=np.linalg.norm(coef-1,axis=1).round(8)
    levels,y=np.unique(dist,return_inverse=True)
    k=len(levels)
    assert k==len(np.unique(coef,axis=0))==(1 if name=='TF' else 4)
    sm=dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),columns=frame.columns.tolist(),levels=np.unique(coef,axis=0).tolist(),n=k)
    summary[name]=sm
    acc=[]
    for p in np.unique(load):
        test=load==p
        assert test.sum()==40 and np.all(np.bincount(y[test])==40//k)
        tr=x[~test];te=x[test];labels=y[~test]
        avg=tr.mean(0);sd=tr.std(0)
        assert np.all(sd>0)
        z=(te-avg)/sd
        for i,col in enumerate(frame.columns[4:8]):
            desc.append([name,p,col,te[:,i].min(),te[:,i].mean(),te[:,i].max(),avg[i],sd[i],z[:,i].mean()])
        if k==1:continue
        means=np.stack([(tr[labels==i].mean(0)-avg)/sd for i in range(k)])
        distances=((z[:,None,:]-means[None,:,:])**2).sum(2)
        pred=distances.argmin(1)
        assert np.all((distances==distances.min(1,keepdims=True)).sum(1)==1)
        cm=np.zeros((k,k),int)
        np.add.at(cm,(y[test],pred),1)
        a=float(np.mean(y[test]==pred))
        acc.append(a)
        folds.append(dict(mode=name,held_out=int(p),fit=240,test=40,accuracy=a,confusion=json.dumps(cm.tolist())))
        for ix,lab in zip(np.flatnonzero(test),pred):
            outputs.append([name,ix+2,p,y[ix]+1,lab+1])
    if acc:sm.update(accuracy=float(np.mean(acc)),minimum=float(min(acc)),maximum=float(max(acc)))
assert len(summary)==5 and len(folds)==28 and len(outputs)==1120 and len(desc)==140
assert len(set((o[0],o[1]) for o in outputs))==1120
pd.DataFrame(folds).to_csv(base/'folds.csv',index=False)
pd.DataFrame(outputs,columns=['mode','excel_row','load','observed','predicted']).to_csv(base/'predictions.csv',index=False)
pd.DataFrame(desc,columns=['mode','load','column','test_min','test_mean','test_max','fit_mean','fit_std','test_mean_z']).to_csv(base/'responses.csv',index=False,encoding='utf-8-sig')
(base/'sources.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
for n,j in summary.items():print(n,j.get('accuracy'),j.get('minimum'),j.get('maximum'))

