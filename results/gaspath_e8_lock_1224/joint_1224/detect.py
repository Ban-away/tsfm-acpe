from measures import *
def read(f):
 parts=data(f)
 u,v,t,d,y,s=parts
 a=np.r_[0,np.flatnonzero((np.diff(u[:,1])!=0)|(np.diff(u[:,2])!=0))+1]
 b=np.r_[a[1:],len(u)]
 uid=u[a,1];cy=u[a,2];val=v[a];test=t[a];deg=y[a]
 assert np.all(cy[deg]>5)
 lengths={(j,c):n for part,sp,j,c,begin,n,hs,ph,elapsed in json.load(open(labels/(f+'.json'))) if part==2}
 secs=s[b-1]+np.array([lengths.get((j,c),0)-u[i-1,5]-1 for j,c,i in zip(uid,cy,b)])
 ids=np.unique(uid)
 count=b-a
 def agg(e):
  z=robust(e,v)
  return np.add.reduceat(z.clip(-4,4),a,axis=0)/count[:,None]
 def center(m):
  r=m.copy()
  for j in ids:
   assert ((uid==j)&(cy<=5)).sum()==5
   r[uid==j]-=np.median(m[(uid==j)&(cy<=5)],axis=0)
  return r
 def analyze(tag,m):
  cal=val&(cy>5)
  for personal in (0,1):
   h=center(m) if personal else m.copy()
   for smooth in (0,1):
    z=h.copy()
    if smooth:
     for i in range(1,len(h)):
      if uid[i]==uid[i-1] and cy[i]>6:z[i]=.4*h[i]+.6*z[i-1]
    z=robust(z,cal)
    cov=np.atleast_2d(np.cov(z[cal].T));cov=.75*cov+.25*np.eye(len(cov))
    dist=np.sqrt(np.maximum(0,((z@np.linalg.inv(cov))*z).sum(1)))
    for rule,score in [('max',abs(z).max(1)),('cov',dist)]:
     thr=np.sort(score[cal])[-1-int(count[cal].sum()//6000)]
     mark=(score>thr)&(cy>5)
     alarms=mark&~(np.roll(mark,1)&(cy>6))
     for j in np.unique(uid[test]):
      g=uid==j;ok=g&(cy>5)&~deg;bad=g&deg
      fp=alarms[ok].sum();on=secs[alarms&bad]
      at=on.min()/3600 if on.size else np.nan
      yield [f,tag,personal,smooth,rule,int(j),thr,int(fp),fp*6000/count[ok].sum(),int(at<=10),int(at<=20),int(fp==0 and at<=10),int(fp==0 and at<=20),int(on.size>0),at,auc(score[ok],score[bad&(secs<=10*3600)]),int(count[ok].sum())]
 def arrays():
  old=Path('../stage5_1224')
  yield 'reg',np.load('../verify_4330039/'+f+'.jointReg.npy')
  for mode in ['full-zero','full-scale','base','q','c','both']:
   work=old if mode.startswith('full') else Path('.')
   yield mode,np.mean([np.load(work/(f+'.'+mode+'_'+str(k)+'.npy')) for k in [42,123,789]],0)
 if f.startswith('DS'):
  ar=np.load(base/(f+'.npz'))['info']
  for k in ['env','sensor']:
   e=np.load(f+'.'+k+'.npz')['e'][ar[:,0]!=0]
   if k=='sensor':sensor=agg(e)
   yield from analyze(k,agg(e))
  truth=np.load(f+'.truth.npy')[ar[:,0]!=0][a]
  active=np.ptp(truth[val],axis=0)>0
  yield from analyze('oracle',truth[:,active])
 for tag,e in arrays():
  yield from analyze(tag,agg(e))
  if f.startswith('DS') and tag in ['both','full-zero','reg']:
   yield from analyze(tag+'+sensor',np.column_stack([agg(e),sensor]))
if __name__=='__main__':
 r=[]
 for f in sys.argv[2:]:r.extend(read(f))
 df=pd.DataFrame(r,columns='family model personal smooth rule unit threshold alarms fp100 by10 by20 clean10 clean20 hit hours auc10 healthy_n'.split())
 df.to_csv(sys.argv[1]+'unit.csv',index=False)
 df.groupby(['family','model','personal','smooth','rule']).mean(numeric_only=True).to_csv(sys.argv[1]+'.csv')
 print(len(df))
