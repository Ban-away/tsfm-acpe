from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,fcntl
D=Path('reports/s32_codex'); R=Path('runs/s32_codex'); A=Path('runs/s26_codex')
def lock(label):
 f=(R/(label+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def save(key,**kw):
 tmp=R/(key+'.tmp.npz');np.savez(tmp,**kw);tmp.replace(R/(key+'.npz'))
def write(key,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert len(df) and df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),key
 tmp=D/(key+'.tmp');df.to_csv(tmp,index=False,float_format='%.10f');tmp.replace(D/(key+'.csv'))
def by(x,g):return np.stack([x[g==k].mean(0) for k in np.unique(g)])
def ci(x):
 j=np.random.default_rng(202632).integers(len(x),size=(5000,len(x)))
 return np.quantile(x[j].mean(1),[.025,.975])
def data():return dict(np.load(R/'input.npz'))
def sig(*paths):
 h=hashlib.sha256()
 for p in paths:
  with open(p,'rb') as f:
   for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def inputs(w):
 t=w[:,:,9];x=np.stack([w[:,:,1],w[:,:,4]/np.sqrt((w[:,:,6]+273.15)/288.15),w[:,:,5]*1000,t],2)
 x=x-x[:,56:64].mean(1,keepdims=True)
 y=x[:,-16:,3].mean(1)
 x[:,64:,3]=0.
 return x,y
def main():
 h=lock('input')
 a=dict(np.load(A/'aligned.npz'));s=dict(np.load(A/'short.npz'))
 w=a['w'];g=a['g'];p=a['f'];t=a['t']
 assert np.array_equal(a['i'],s['i']) and np.max(abs(w[:,:,-8:].mean(2)-w[:,:,9]))<1e-7
 assert np.isfinite(w).all() and (np.diff(t)>=160).all()
 M=pd.read_pickle('runs/sec_v4/minmask.pkl')
 u=M.index.to_numpy(dtype='datetime64[m]').astype(int)
 times=(t[:,None]+np.arange(-64,96))//60;ix=np.searchsorted(u,times)
 assert (u[ix]==times).all() and (M.segment.values[ix]==g[:,None]).all() and M.usable.values[ix].all()
 assert len(np.unique(g))==75 and [len(np.unique(g[p==k])) for k in range(3)]==[28,17,30]
 assert np.array_equal(p,np.searchsorted(np.array(['2023','2024'],dtype='datetime64[s]').astype(int),t,'right'))
 x,y=inputs(w)
 z=w[:128].copy();z[:,64:,9:]+=37
 assert np.allclose(inputs(z)[0],x[:128])
 z=w[:128].copy();z[:,:,9:]+=42
 assert np.allclose(inputs(z)[0],x[:128]) and np.allclose(inputs(z)[1],y[:128])
 raw=x[:,-8:,0].mean(1)
 assert np.allclose(abs(raw),a['power'])
 std=np.sqrt((x[p==0]**2).mean((0,1)));assert min(std)>0
 save('input',x=x.astype('f'),sd=std.astype('f'),y=y,g=g,p=p,dp=raw,legacy=y-s['power'][:,1,2],linear=y-s['linear'][:,1,2])
 rows=[];counts=[]
 for k in range(3):
  b=p==k;counts.append([k,sum(b),len(set(g[b])),sum(abs(raw[b])>=60)])
  for sign in (-1,1):
   ii=np.flatnonzero(b&(sign*raw>=60))
   v=sign*x[ii,64:];end=v[:,-8:].mean(1)
   ok=(end[:,1]>0)&(end[:,2]>0)
   T=sign*(w[ii,64:,9]-w[ii,56:64,9].mean(1,keepdims=True))
   fin=T[:,-8:].mean(1); ok&=fin>0
   v[:,:,3]=T;end[:,3]=fin
   for j,name in enumerate(['power','speed','pressure','outlet']):
    u=v[ok,:,j];q=end[ok,j]
    running=(u>=q[:,None]*.5);cross=running[:,2:]&running[:,1:-1]&running[:,:-2]
    first=np.where(cross.any(1),cross.argmax(1)+1,999)
    if j==0:allcross=[]
    allcross.append(first)
   H=np.stack(allcross,1);valid=(H<999).all(1);H=H[valid]
   for j,name in enumerate(['power','speed','pressure','outlet']):
    a0=H[:,j]-H[:,1];rows.append([k,sign,name,len(ii),sum(ok),sum(valid),np.median(H[:,j]),*np.quantile(a0,[.1,.5,.9]),np.mean(a0>0)])
 write('timing',rows,'fold direction quantity candidates coherent valid median_s q10_vs_speed median_vs_speed q90_vs_speed later')
 write('sample',counts,'fold windows segments moving')
 print('validated',counts)
if __name__=='__main__':main()
