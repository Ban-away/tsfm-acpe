from common5 import *
D=Path('reports/s8_codex')
fit=last<np.load(O/'selected.npz')['cuts'][1]
b=np.quantile(x[q[fit],1],[1/3,2/3])
band=np.digitize(x[q,1],b)
def save(name,rows,cols):
 t=pd.DataFrame(rows,columns=cols.split()); t.to_csv(D/(name+'.csv'),index=False,float_format='%.8f');print(t.round(3).to_string(index=False))
rows=[]
for L in (1,5,15,30,60):
 j=q[fit];X=x[j];g=s[fit]
 A=np.column_stack([X[:,1:],X[:,0]-X[:,1],X-x[j-L]])
 A=np.column_stack([np.ones(len(A)),(A-A.mean(0))/A.std(0)])
 Y=y[j]-y[j-L]
 assert np.isfinite(Y).all()
 E=Y-A@np.linalg.lstsq(A,Y,rcond=None)[0]
 for k in range(3):
  m=band[fit]==k
  vals=[]
  for r in np.unique(g[m]):
   z=E[m&(g==r)]
   if len(z)<20:continue
   a=pd.DataFrame(z[:,:3]).rank().corr().values
   vals.append([a[1,2],a[0,1],a[0,2],*np.median(abs(z[:,:3]),0),np.median(abs(z[:,3:]))])
  rows.append([L,k,len(vals),*np.median(vals,0)])
save('bands',rows,'minutes power_group segments speed_pressure temp_speed temp_pressure temp_mad0 speed_mad0 press_mad0 local_mad0')
# Compare natural load changes in disjoint 64 min blocks.
j=I[fit][::13];assert (np.diff(q[j])>=64).all()
a=q[j,None]+np.arange(-63,1)
p=x[a,1];v=np.diff(p,axis=1)
i=np.arange(len(j)); t=1+10+np.argmax(abs(v[:,10:44]),axis=1)
u=a[i,t];dp=x[u,1]-x[u-1,1]
limit=np.quantile(abs(dp),.9)
cols='direction min_after windows runs power temperature speed pressure local_abs'
rows=[]
for sign in [1,-1]:
 m=(dp*sign>=limit);g=s[j[m]]
 base=u[m,None]+np.arange(-3,0)
 for lag in (0,1,3,5,10,15):
  at=u[m]+lag
  d=y[at]-y[base].mean(1)
  r=np.column_stack([x[at,1]-x[base,1].mean(1),d[:,:3],np.median(abs(d[:,3:]),1)])
  rows.append([sign,lag,len(g),len(np.unique(g)),*np.median([np.median(r[g==k],0) for k in np.unique(g)],0)])
save('natural',rows,cols)
