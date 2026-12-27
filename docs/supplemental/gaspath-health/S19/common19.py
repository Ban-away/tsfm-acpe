from time19 import *
import sys,fcntl,os
def guard(name):
 f=(R/(name+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def write(name,rows,cols):
 df=pd.DataFrame(rows,columns=cols.split());assert len(df) and not df.isna().any().any()
 tmp=D/(name+'.tmp');df.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(D/(name+'.csv'))
def data(H):
 with np.load(R/f'set{H}.npz') as z:v=z['v'];a=z['a']
 assert np.isfinite(v).all()
 ends=np.arange(8,H+1,8)
 i=np.repeat(np.arange(len(a)),len(ends));t=np.tile(ends,len(a))
 sign=a[i,3]/200
 assert np.max(abs(v[i,t+64,0]-v[i,63,0]-200*sign))<.1
 base=v[:,55:64].mean(1)
 y=(v[i[:,None],t[:,None]+np.arange(62,65),10:].mean((1,2))-base[i,10:].mean(1))
 return v,a,i,t,sign,y
def delay(t,kind):
 df=pd.read_csv(D/'paired_lag.csv',dtype={'horizon':str})
 d=[]
 for name in ['speed','pressure']:
  r=df[(df.partition==0)&(df.related==name)].set_index('horizon')
  u=np.rint(r.loc[['32','64','96'],'seg_median'].values)
  if kind=='fixed':u[:]=u[-1]
  if kind=='reverse':u=u[::-1]
  if kind=='wrong':u[:]=16
  if kind in ['sync','zero']:u[:]=0
  d.append(np.rint(np.interp(t,[32,64,96],u)))
 return np.stack(d,1).astype(int)
def clocks(v,i,t,kind):
 offset=np.zeros((len(i),8),int)
 offset[:,6:]=delay(t,kind)
 idx=t[:,None,None]+np.arange(17,65)-offset[:,:,None]
 assert idx.min()>=0 and np.all(idx<=t[:,None,None]+64)
 z=v[i[:,None,None],idx,(np.arange(8)%4)[None,:,None]]
 return (z-z[:,:,-1:]).astype(np.float32)
