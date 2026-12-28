from monitor22 import *
def roll(temp,L):
 s=np.pad(temp.cumsum(1),((0,0),(1,0),(0,0)))
 def avg(a,n):return (s[:,a+n:a+n+97-L]-s[:,a:a+97-L])/n
 base=avg(64-L,L)
 x=avg(64,L//2)-base;y=avg(64+L//2,L//2)-base
 return x,y
def contrast(x,y):
 x=x-np.median(x,2,keepdims=True)
 y=y-np.median(y,2,keepdims=True)
 return np.where(x*y>0,np.sign(x)*np.minimum(abs(x),abs(y)),0)
def main():
 lockfile=lock('multiscale')
 ids,w,z,y,g,f=get(96);k=6;tr=f==0;c=f==1;b=f==2
 out=np.load(R/'all96.npz')
 src=np.load(R/'triple0.npz')
 v=src['values'][np.searchsorted(src['ids'],ids),:6].astype(float)
 extra,_=stats(features(w,z),y,g,f,v)
 extra[:,:,:2]=out['physics'][:,:,:2];extra[:,:,3:]=v[:,:,3:]
 e=np.delete(unpack(y)-unpack(extra),2,axis=2)
 P=correction(k,.2)
 a=vec(P@e);mu=np.median(a[tr],0);sd=np.maximum(1.4826*np.median(abs(a[tr]-mu),axis=0),[.1,.01]+[.01]*9)
 q=score((a-mu)/sd)
 fixed=np.stack([abs(q[:,:,:2]).max((1,2)),abs(q[:,:,2]).max(1)],1)
 rows=[];alerts=[]
 for L in (4,8,16,32):
  x,u=roll(w[:,:,-8:],L);orig=contrast(x,u)
  sc=np.column_stack([fixed,abs(orig).max((1,2))])
  scales=np.array([quantile(o,g[c],.90) for o in sc[c].T])
  cut=scales*quantile((sc[c]/scales).max(1),g[c],.95)
  bad=(sc>cut).any(1)
  rows.append([L,cut[-1],meanby(bad[c],g[c]).mean(),meanby(bad[b],g[b]).mean()])
  for start in [0,17,49]:
   for rise in (0,4,16,96-start):
    t=np.arange(160)+.5-64-start
    wave=(t>0).astype(float) if not rise else np.clip(t/rise,0,1)
    w1,w2=roll(wave[None,:,None],L)
    ok=[]
    for j in range(8):
     for sign in (-1,1):
      loc=np.eye(8)[j]*sign*2
      d=sign*contrast(x[b]+w1*loc,u[b]+w2*loc)
      rb=e[b].copy();rb[:,:,2:]+=wave[64:].reshape(6,16).mean(1)[:,None]*loc
      common=abs(score((vec(P@rb)-mu)/sd)[:,:,2]).max(1)
      ok.append((d[:,:,j].max(1)>cut[2])&(d.min((1,2))>=-cut[2])&((d.max(1)>cut[2]).sum(1)==1)&(common<=cut[1])&~bad[b])
    hit=meanby(np.mean(ok,0),g[b]).mean()
    alerts.append([L,start,rise,hit])
    if L==4:
     T=pd.read_csv(D/'joint_alert.csv')
     ref=T[(T.model=='triple0')&(T.cap==.2)&(T.onset==start)&(T.rise==rise)&(T.target=='single')]
     assert abs(hit-ref.exact.iloc[0])<1e-7
 write('intervals',alerts,'span onset rise exact')
 write('intervals_bg',rows,'span local_cut calibration late')
if __name__=='__main__':main()
