from common5 import *
D=Path("reports/s7_subsystem")
cuts=np.load(O/"selected.npz")["cuts"]
# All eligible endpoints with identical inclusion as S7-D.
valid=np.load(O/"match1.npz")['ref'][:,0]>=0
T=y[q,:3]
X=x[q];DX=X-x[q-5];DY=T-y[q-5,:3]
Z=np.column_stack([X[:,1:],X[:,0]-X[:,1],DX[:,1:],DX[:,0]-DX[:,1]])
fit=valid&(last<cuts[1])
G=Z[fit];A=DY[fit]
B=np.linalg.lstsq(G-G.mean(0),A-A.mean(0),rcond=None)[0]
res=DY-(Z-G.mean(0))@B-A.mean(0)
rows=[]
for phase,m in [('cal',(first>=cuts[1])&(last<cuts[2])),('late',first>=cuts[2])]:
 for kind,vals in [('level',T),('change',DY),('conditional',res)]:
  for i,j,lab in [(1,2,'speed_pressure'),(0,1,'temperature_speed'),(0,2,'temperature_pressure')]:
   v=[];n0=0
   for group in np.unique(s[m&valid]):
    u=vals[(s==group)&m&valid][:,[i,j]]
    if len(u)<30 or not np.all(np.std(u,axis=0)>0):continue
    v.append(np.corrcoef(u.T)[0,1]);n0+=len(u)
   rows.append([phase,kind,lab,len(v),n0,*np.quantile(v,[.25,.5,.75]),np.mean(np.array(v)>0)])
T=pd.DataFrame(rows,columns='period series pair runs endpoints p25 median p75 positive_share'.split())
print(T.round(3).to_string(index=False))
T.to_csv(D/'association.csv',index=False,float_format='%.8f')