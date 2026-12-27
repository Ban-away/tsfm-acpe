from common5 import *
D=Path('reports/s8_codex');c=np.load(O/'selected.npz')['cuts']
m=pd.read_pickle('runs/sec_v4/minmask.pkl')
times=m.index.asi8//60000000000
assert (times[q]==tm).all() and (times[q]-times[q-63]==63).all()
assert (m.segment.values[q]==s).all() and (m.segment.values[q-63]==s).all()
assert (m.usable.values[q-63]).all()
fit=last<c[1];cal=(first>=c[1])&(last<c[2]);late=first>=c[2]
assert np.all(fit|cal|late)
assert last[fit].max()<first[cal].min() and last[cal].max()<first[late].min()
for f in [fit,cal,late]:
 j=I[f]
 assert (np.diff(tm[j])[np.diff(s[j])==0]==5).all()
rows=[];ans=[]
for role,M in [('fit',fit),('cal',cal),('late',late)]:
 lens=np.unique(s[M],return_counts=True)[1]
 for h in [1,6,24]:
  count=lens//(12*(h+2)+1)
  rows.append([role,h,M.sum(),len(lens),count.sum(),(count>0).sum(),count.max()/count.sum()])
def save(name,rows,cols):
 t=pd.DataFrame(rows,columns=cols.split()); t.to_csv(D/(name+'.csv'),index=False,float_format='%.8f');print(t.round(3).to_string(index=False))
save('support',rows,'period hours points segments trials units_present max_share')
# Cross-check conditional relationships using robust ranks and within-segment variation.
Y=y[q,:3]-y[q-5,:3]
T=x[q];dT=T-x[q-5]
base=np.column_stack([T[:,1:],T[:,0]-T[:,1],dT[:,1:],dT[:,0]-dT[:,1]])
ctrl=np.column_stack([aux[q,:2],aux[q,:2]-aux[q-5,:2]])
for label,A in [('operating',base),('with_control',np.column_stack([base,ctrl]))]:
 ok=np.isfinite(A).all(1); learn=fit&ok
 X=(A-A[learn].mean(0))/A[learn].std(0)
 X=np.column_stack([np.ones(len(A)),X])
 co=np.linalg.lstsq(X[learn],Y[learn],rcond=None)[0]
 E=Y-X@co
 for phase,ms in [('cal',cal),('late',late)]:
  for name,cut in [('all',ok),('stable',tag==0),('up',tag==1),('down',tag==-1)]:
   M=ms&ok&cut
   corr=[];nt=0
   for g in np.unique(s[M]):
    ids=I[M&(s==g)]
    if len(ids)<20:continue
    z=pd.DataFrame(E[ids]).rank().corr().values
    nt+=len(ids);corr.append([z[1,2],z[0,1],z[0,2]])
   if corr:
    v=np.asarray(corr)
    ans.append([label,phase,name,M.sum(),len(v),nt,*np.median(v,axis=0),np.mean(v[:,0]>0)])
save('group_review',ans,'features period tag available runs n speed_pressure temp_speed temp_pressure positive')
