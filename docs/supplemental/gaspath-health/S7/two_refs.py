from common5 import *
D=Path('reports/s7_codex')
sel=np.load(O/'selected.npz')
a,b,m,c=[sel[k] for k in ('a','r','mode','cuts')]
keep=(m==0)&(last[a]<c[1])&(tag[a]==0)
l,h=a[keep],b[keep]
X=x[q,1:]/[40,.5,.35];Y=y[q]
M=X[l]-X[h]
coef=np.linalg.solve(M.T@M+1.e-4*np.eye(3),M.T@(Y[l]-Y[h]))
v=np.load(O/'match1.npz')
i=a[m==1];r=v['ref'][i];d=v['dist'][i]
gap=tm[i,None]-tm[r]
ix,j,k=np.where((r[:,:,None]>=0)&(r[:,None,:]>=0)&(gap[:,None,:]>=4*gap[:,:,None])&(gap[:,None,:]-gap[:,:,None]>=30*1440))
d0,d1=d[ix,j],d[ix,k]
order=np.lexsort((d1+d0,abs(d1-d0),ix))
order=order[abs(d0-d1)[order]<=.05]
p=order[np.unique(ix[order],return_index=True)[1]]
ii,jj,kk=ix[p],j[p],k[p]
i,u,v=i[ii],r[ii,jj],r[ii,kk]
assert np.all((s[u]!=s[v])&(last[u]<first[i])&(last[v]<first[i])&(tag[u]==0)&(tag[v]==0))
df=[]
for phase,ms in [('all',i>=0),('cal',(first[i]>=c[1])&(last[i]<c[2])),('last',first[i]>=c[2])]:
 idx=np.where(ms)[0]
 used=set();unique=[]
 for g in idx:
  if u[g] in used or v[g] in used:continue
  unique.append(g);used.update([u[g],v[g]])
 for level,A in [('raw',Y),('adj',Y-X@coef)]:
  def err(t):
   e=A[i]-A[t]
   return np.column_stack((abs(e[:,:3]),np.sqrt((e[:,3:]**2).mean(1))))
  z=err(v)-err(u)
  for kind,idx0 in [('all',idx),('once',np.array(unique))]:
   n=idx0
   H=by(z[n],s[i[n]])
   for g,field in enumerate(['temp','shaft','press','local']):
    df.append([phase,level,kind,field,len(n),len(H),np.median((tm[i[n]]-tm[u[n]])/1440),np.median((tm[i[n]]-tm[v[n]])/1440),np.mean((d1[p]-d0[p])[n]),H[:,g].mean(),*ci(H[:,g])])
out=pd.DataFrame(df,columns='period model reuse field n runs median_near_d median_far_d mean_d_diff effect lo hi'.split())
out.to_csv(D/'age_two.csv',index=False,float_format='%.8f')
print(out.query('model=="adj" and (field=="temp" or (period=="last" and reuse=="all"))').round(3).to_string(index=False))
