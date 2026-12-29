"""Post hoc audit of segment reuse. No fitting or labels."""
from matched37 import *
def main():
 z=blocks()
 rows=[]
 for scale in (1.,.5):
  d=links(z,scale,False)
  gb=d.groupby(['left','right'])
  df=gb.median()
  df['n']=gb.size()
  df=df[df.n>=5].sort_values(['n'],ascending=False,kind='mergesort')
  pairs=df.index.to_list()
  used=set();selected=[]
  for a,b in pairs:
   if a in used or b in used:continue
   selected.append((a,b));used.update([a,b])
  cases={'all':df,'disjoint':df.loc[selected],'at_least_30':df[df.n>=30]}
  for name,f in cases.items():
   ids=set(v for ab in f.index for v in ab)
   keep=[f.loc[[v not in ab for ab in f.index]] for v in sorted(ids)]
   t=f['T'];mix=(t>0)&(f.CP<0)&(f.F>0)
   rows.append([scale,name,len(f),len(ids),f.n.sum(),sum(t>0),t.median(),min(k['T'].median() for k in keep),max(k['T'].median() for k in keep),sum(mix),f.CP.median(),f.F.median(),f.D.median()])
 out=pd.DataFrame(rows,columns='tolerance subset groups segments matched_pairs temperature_positive median_T leave_one_min leave_one_max pattern median_CP median_F median_D'.split())
 out.to_csv(D/'reuse.csv',index=False,float_format='%.9f')
if __name__=='__main__':main()
