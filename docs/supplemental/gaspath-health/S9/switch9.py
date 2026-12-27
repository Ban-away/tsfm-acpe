from gate9 import *
rows=[]
for g in ['all','g0','g1','g2','g3']:
 for k in allmodels:
  z,b=combine(g,k)
  for w in ws:
   for label,m in [('cal',cal),('late',te)]:
    j=I[m&(age>=w)]
    use=(abs(tag[j])==1)|(abs(tag[j-w])==1)
    e=abs(diff(w,T-z)[j,0]);r=abs(diff(w,T-b)[j,0])
    v=by(np.column_stack([e,r,np.where(use,e,r),use.astype(float)]),s[j])
    d=v[:,2]-v[:,1]
    rows.append([g,k,label,5*w,len(j),len(v),*v.mean(0),d.mean(),*ci(d),sum(d<0)])
p=pd.DataFrame(rows,columns='cohort model period minutes points runs history_mae light_mae gate_mae switched diff lo hi wins'.split())
p.to_csv(D/'switch.csv',index=False,float_format='%.9f')
print(p.query("cohort!='all' and minutes==1440").groupby(['period','model'])[['history_mae','light_mae','gate_mae','switched','diff']].mean().round(5))
