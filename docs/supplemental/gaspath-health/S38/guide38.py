from sample38 import *
def main():
 z=blocks();m,x=minute();t=m.index.values.astype('datetime64[s]').astype(int)
 a=np.searchsorted(t,np.rint(z.day.to_numpy()*86400).astype(int))[:,None]+np.arange(30)
 z['angle']=x(487)[a].mean(1)
 out=[];cm=[]
 for lo,hi in [(7,14),(30,120)]:
  for same in ([True,False] if lo==7 else [False]):
   b=links(z,1.,same,(lo,hi))
   gb=lambda q:q.groupby(['left','right'])
   b=b[gb(b)['T'].transform('size')>=5].dropna(subset=['angle'])
   assert len(b) in (3396,2219,4041)
   for cut in [1000,.1,.05,.025,.01]:
    q=b[abs(b.angle)<=cut];q=q[gb(q)['T'].transform('size')>=5]
    med=gb(q).median();aa=gb(b).median().loc[med.index]
    out.append([lo,int(same),cut,len(q),len(med),sum(med['T']>0),med['T'].median(),abs(med['T']).median(),aa['T'].median(),abs(aa['T']).median(),abs(med['CP']).median(),abs(med['N']).median()])
   for label,df in [('within',b-gb(b).transform('median')),('group',gb(b).median())]:
    r=df[['angle','T','N','CP','F','inlet','power']].corr('spearman').loc['angle'].values[1:]
    cm.append([lo,int(same),label,len(df),*r])
 table('narrow',out,'minimum_days same degrees pairs groups higher T abs_T before_T before_abs_T abs_P abs_N')
 table('guide_correlation',cm,'minimum_days same scope count T N P F inlet power')
 # Remove within-segment medians among all eligible stable blocks as an additional cross-check.
 u=z.dropna();center=u-u.groupby('g').transform('median')
 r=center[['angle','T','N','CP','F','inlet','power']].corr('spearman').loc['angle'].values[1:]
 table('stable_correlation',[[len(u),*r]],'count T N P F inlet power')
if __name__=='__main__':main()
