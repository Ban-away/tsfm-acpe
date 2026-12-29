from pathlib import Path
import numpy as np,pandas as pd
from matched37 import minute,blocks,links
from base21 import load
R=Path('runs/s38_codex');D=Path('reports/s38_codex')
def table(k,rows,h):
 f=pd.DataFrame(rows,columns=h.split())
 assert len(f) and np.isfinite(f.select_dtypes('number')).all().all(),k
 f.to_csv(D/(k+'.csv'),index=False,float_format='%.10g')
def main():
 d=load();m,x=minute();t=m.index.values.astype('datetime64[s]').astype(int)
 e=np.load('runs/s26_codex/aligned.npz')['end'];w=np.searchsorted(t,e-60)[:,None]+np.arange(-63,1)
 g=d['grp'];p=d['period'];i=d['step']
 assert (t[w]==e[:,None]+60*np.arange(-64,0)).all() and (m.segment.values[w]==g[:,None]).all() and m.usable.values[w].all()
 assert (np.diff(g)>=0).all() and (np.diff(e)>=1800).all()
 assert all(g[p==u].max()<g[p==u+1].min() and e[p==u].max()+3840<=e[p==u+1].min() for u in (0,1))
 T=(x(90)+x(94))/2
 assert np.array_equal(np.stack([x(155),T,x(66)],1)[w],d['h'])
 j=w[:,-30:]
 B=lambda k:k[j].mean(1)
 probes=np.stack([B(x(n)) for n in (220,221,222,223,224,227,228,229)],1)
 y=np.stack([probes.mean(1),B(x(262)/np.sqrt((T+273.15)/288.15)),1000*B(x(60))],1)
 assert abs(y[:,0]-d['Y']).max()<1.e-6 and np.isfinite(y).all()
 vane=x(487)[w]
 assert np.isfinite(vane).all()
 np.savez(R/'sample.npz',p=p,g=g,i=i,Y=y,h=d['h'],Z=d['Z'],move=d['move'],guide=vane)
 table('sample',[[s,len(set(g[p==s])),sum(p==s),sum((p==s)&(i>=48)),sum((p==s)&(i>=48)&d['move']),float(abs(y[p==s,0]-d['Y'][p==s]).max())] for s in range(3)],'phase groups windows after_day moving target_error')
 # Reuse identical S37 pair assignments. Extra variables are never distance inputs.
 z=blocks();ind=np.searchsorted(t,np.rint(z.day.to_numpy()*86400).astype(int))[:,None]+np.arange(30)
 assert np.all(t[ind]==np.rint(z.day.to_numpy()*86400).astype(int)[:,None]+60*np.arange(30))
 for col,k in zip(('angle','va','vb'),(487,201,202)):z[col]=x(k)[ind].mean(1)
 rows=[];corr=[]
 for lo,hi in [(7,14),(30,120)]:
  b=links(z,1.,False,(lo,hi))
  gb=lambda q:q.groupby(['left','right'])
  b=b[gb(b)['T'].transform('size')>=5]
  assert len(b)==(2219 if lo==7 else 4041)
  v=b.dropna(subset=['angle','va','vb'])
  for label,q in [('pairs',v),('groups',gb(v).median())]:
   r=q[['angle','va','vb','T','N','CP','F']].corr('spearman').loc['angle'].to_numpy()[1:]
   corr.append([lo,label,len(q),*r])
  for cut in [1000,.5,.2]:
   q=v[abs(v.angle)<=cut];q=q[gb(q)['T'].transform('size')>=5]
   med=gb(q).median();a=gb(b).median().loc[med.index]
   for group,df in [('restricted',med),('same_groups_initial',a)]:
    r=df['T']
    rows.append([lo,cut,group,len(q) if group=='restricted' else int(gb(b).size().loc[med.index].sum()),len(df),sum(r>0),r.median(),abs(r).median(),abs(df.angle).median(),abs(df.N).median(),abs(df.CP).median(),abs(df.F).median()])
 table('vane',rows,'minimum_days degrees subset pairs groups higher median_T abs_T abs_angle abs_N abs_CP abs_F')
 table('association',corr,'minimum_days subset count VA VB temperature speed pressure flow')
if __name__=='__main__':main()
