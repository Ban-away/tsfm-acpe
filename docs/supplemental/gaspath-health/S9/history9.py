from three_review import *
# Stratify by endpoint operating history. Equal weighting across eligible segments.
out=[]
for g in ['g0','g1','g2','g3','all']:
 for stage in ['short','direct']:
  P={k:np.stack([get(g,stage,k,sd) for sd in [42,123,789]]) for k in kinds}
  for w in ([1] if stage=='short' else ws):
   for label,mask in [('cal',cal),('late',te)]:
    j=I[mask] if stage=='short' else I[mask&(age>=w)]
    u=np.searchsorted(ev,j)
    vals={}
    for k in kinds:
     pred=P[k][:,u] if stage=='short' else P[k][:,u]-P[k][:,u-w]
     vals[k]=abs((y[q[j]]-y[q[j]-w*5])-pred).mean(0)
    vals['random']=np.mean([vals['rand'+str(i)] for i in [1,2,3]],0)
    for name,m in [('all',np.ones(len(j),bool)),('stable',tag[j]==0),('moving',abs(tag[j])==1)]:
     b=s[j[m]]
     ug,ix,cnt=np.unique(b,return_inverse=True,return_counts=True)
     ok=cnt>=20 if name!='all' else cnt>=1
     if not ok.any():continue
     comp={}
     for k in ['pre','shortOnly','raw','random']:
      v=vals[k][m]
      t=np.column_stack([v[:,:3],v[:,3:].mean(1)])
      comp[k]=np.stack([np.bincount(ix,weights=col)/cnt for col in t.T],axis=1)[ok]
     for k in ['shortOnly','raw','random']:
      for c,field in enumerate(['common','speed','pressure','local']):
       a=comp['pre'][:,c];r=comp[k][:,c]
       out.append([g,label,w*5,name,k,field,len(a),cnt[ok].sum(),a.mean(),r.mean(),(a-r).mean(),(a<r).sum()])
t=pd.DataFrame(out,columns='cohort period minutes state other field runs points pre_mae other_mae diff wins'.split())
t.to_csv(D/'history.csv',index=False,float_format='%.8f')
print(t.query("cohort!='all' and period=='late' and field=='common' and other=='shortOnly'").groupby(['minutes','state'])[['runs','pre_mae','other_mae','diff']].mean().round(4))
