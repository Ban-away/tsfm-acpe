from pathlib import Path
import numpy as np,pandas as pd,json,sys
base=Path('../dyn_1360226')
labels=Path('../role_pilot_0040422')
out=Path('.')
families=['DS02','DS04','HPC','HPTLPT']
def auc(a,b):
 h=np.sort(a)
 return (np.searchsorted(h,b,'left')+np.searchsorted(h,b,'right')).mean()/(2*len(a))
def data(f):
 meta=np.load(base/(f+'.meta.npz'));u=meta['info'];dyn=meta['dyn'];va=u[:,0]==1;te=u[:,0]==2
 assert not np.any(va&(u[:,3]==0))
 y=u[:,3]==0
 lab=json.load(open(labels/(f+'.json')))
 t={};L={}
 for part,sp,i,c,b,n,hs,ph,ratio in lab:
  if part==2 and not hs:
   t[i,c]=L.get(i,0);L[i]=t[i,c]+n
 secs=np.array([t.get((i,c),-1e12)+end+1 for i,c,end in u[:,[1,2,5]]])
 assert np.array_equal(y,secs>0)
 return u,va,te,dyn,y,secs
def windows(u,va,te,dyn,y,secs):
 stage=y&(u[:,4]<.1)
 for j in np.unique(u[te,1]):
  g=np.flatnonzero(te&(u[:,1]==j))
  q=u[g];a=y[g];d=dyn[g]
  assert (np.diff(q[:,2])>=0).all() and (np.diff(a.astype(int))>=0).all()
  assert np.all(np.diff(q[:,5])[np.diff(q[:,2])==0]==60)
  yield int(j),g,q,a,d,stage[g],secs[g]
def robust(e,va):
 a=e-np.median(e[va],0)
 return a/np.maximum(np.median(abs(a[va]),0),1e-7)
def trigger(s,q,thr):
 bad=s>thr
 active=np.r_[False,False,bad[2:]&bad[1:-1]&bad[:-2]&(q[2:,2]==q[:-2,2])]
 return active&~np.roll(active,1)
def score(f,tag,e,parts,close):
 assert np.isfinite(e).all()
 u,va,te,dyn,y,secs=parts
 s=abs(robust(e,va)).max(1);thr=np.quantile(s[va],.99,method='higher')
 for j,g,q,a,d,early,ts in windows(*parts):
  h=~a
  v=s[g];err=abs(e[g]).mean(1)
  hits=trigger(v,q,thr);bad=v>thr
  first=ts[hits&a].min()/3600 if (hits&a).any() else np.nan
  yield [f,tag,j,err[h].mean(),err[h&d].mean(),err[h&~d].mean(),err[h&close[g]].mean(),auc(v[h],v[a]),auc(v[h&d],v[a&d]),auc(v[h],v[early]),bad[h].mean(),bad[h&d].mean(),bad[early].mean(),hits[h].sum(),hits[h].mean()*6000,int(hits[early].any()),int(first<=10),int(first<=20),int(np.isfinite(first)),first,thr,h.sum()]
def files(f):
 for file in sorted(out.glob(f+'.*.npy')):
  if file.name.split('.')[1] in ('order','jointReg') and file.name.count('.')>2:continue
  if file.name.endswith('.order.npy'):continue
  yield file.name.split('.')[1],file
 for tag in ['tcn','shuffled','lagMLP','lag','lagShuffle','chrono','matched']:
  yield 'prior'+tag,base/(f+'.'+tag+'.npy')
if __name__=='__main__':
 rows=[]
 for f in families:
  parts=data(f);close=np.load(f+'.range.npz')['strength']==0
  for tag,file in files(f):
   rows.extend(score(f,tag,np.load(file),parts,close))
 df=pd.DataFrame(rows,columns='family tag unit err dynerr lowerr nearerr auc dynauc earlyauc fpr dynfpr early_tpr alarms fp100 earlyhit by10 by20 hit hours thr healthy_n'.split())
 df['method']=df.tag.str.split('_').str[0]
 df.to_csv('units.csv',index=False)
 per=df.groupby(['family','method','unit']).mean(numeric_only=True).reset_index()
 m=per.drop(columns='unit').groupby(['family','method']).mean()
 m.to_csv('methods.csv')
 df.groupby(['family','tag']).mean(numeric_only=True).to_csv('seeds.csv')
 print(m.loc[m.index.get_level_values(1).isin(['allBase','stableBase','count','allPlus','stablePlus','allGate','jointReg','joint','bias']),['err','dynerr','nearerr','auc','earlyauc','fp100','by10']].round(4))
