from pathlib import Path
import numpy as np,pandas as pd
D=Path('reports/s19_codex');R=Path('runs/s19_codex')
def summary(x,g):
 u=np.unique(g)
 med=np.array([np.median(x[g==i]) for i in u])
 ci=np.quantile(np.median(np.random.default_rng(1901).choice(med,(5000,len(med))),1),[.025,.975])
 return [len(x),len(u),np.sum(x>0),np.sum(x==0),np.sum(x<0),np.sum(med>0),*np.quantile(x,[.25,.5,.75]),np.median(med),*ci]
def timing(v,L,hold=3):
 x=np.concatenate([v[:,:,2:4],v[:,:,10:].mean(2,keepdims=True),v[:,:,10:]],2)
 h=x[:,55:64];t=x[:,64+L-8:65+L]
 base=np.median(h,1);end=np.median(t,1);delta=end-base
 mad=1.4826*np.maximum(np.median(abs(h-base[:,None]),1),np.median(abs(t-end[:,None]),1))
 ok=(abs(delta)>3*mad)
 w=np.lib.stride_tricks.sliding_window_view
 sm=w(x[:,62:65+L],3,axis=1).mean(-1)
 y=np.sign(delta[:,None])*(sm-base[:,None])>=abs(delta[:,None])*.5
 hit=w(y,hold,axis=1).all(-1)
 t50=np.where(ok&hit.any(1),hit.argmax(1),np.nan)
 z=w(x[:,59:65+L],5,axis=1).mean(-1)
 peak=(np.sign(delta[:,None])*(z[:,5:]-z[:,:-5])).argmax(1)
 return t50,peak,delta
def main():
 rows=[];paired=[];probes=[]
 for H in [96,32]:
  z=np.load(R/f'set{H}.npz');a=z['a'];v=z['v']
  g=a[:,1];ts={}
  for L in ([32,64,96] if H==96 else [32]):
   t,peak,d=timing(v,L);ts[L]=t
   for h in range(3):
    for sub,m in [('all',a[:,2]==h),('up',(a[:,2]==h)&(a[:,3]>0)),('down',(a[:,2]==h)&(a[:,3]<0)),('unseenS3',(a[:,2]==h)&(a[:,5]==0))]:
     for k,name in enumerate(['speed','pressure']):
      for metric,q in [('half',t),('peak',peak)]:
       gap=q[:,2]-q[:,k];idx=m&np.isfinite(gap)
       if idx.sum():rows.append([H,L,h,sub,name,metric,m.sum(),np.sum(m&(d[:,k]*a[:,3]>0)&(d[:,2]*a[:,3]>0)),*summary(gap[idx],g[idx])])
      if sub=='all' and H==L:
       for j in range(8):
        gap=t[:,j+3]-t[:,k];idx=m&np.isfinite(gap)
        if idx.sum():probes.append([H,h,name,j+1,*summary(gap[idx],g[idx])])
  if H==96:
   for h in range(3):
    for k,name in enumerate(['speed','pressure']):
     gap=np.array([ts[l][:,2]-ts[l][:,k] for l in [32,64,96]]).T
     ix=(a[:,2]==h)&np.isfinite(gap).all(1)
     if ix.any():
      for j in range(3):paired.append([h,name,[32,64,96][j],*summary(gap[ix,j],g[ix])])
      paired.append([h,name,'96minus32',*summary(gap[ix,2]-gap[ix,0],g[ix])])
 columns='events segments later equal earlier seg_later q25 median q75 seg_median low high'
 for f,arr,head in [('timing',rows,'window horizon partition subset related rule total coherent'),('paired_lag',paired,'partition related horizon'),('probes',probes,'window partition related probe')]:
  df=pd.DataFrame(arr,columns=(head+' '+columns).split())
  df.to_csv(D/(f+'.csv'),index=False,float_format='%.4f')
  if f=='timing':print(df.query("window==horizon and subset=='all'").to_string(index=False))
  if f=='paired_lag':print(df.query("horizon=='96minus32'").to_string(index=False))
if __name__=='__main__':main()
