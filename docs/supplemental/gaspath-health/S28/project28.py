from model28 import *
import model28
original=model28.prepare
def projected(w,mode,B):
 if mode=='commonNP':return original(w,'residual',B)
 assert mode=='commonP'
 x,y=signals(w);v=bank(x[:,:,:1])@B;z=center(y)-v
 x[:,64:,1:]=np.nan;z[:,64:]=np.nan
 return np.concatenate([center(x),z],-1),v
def run(card):
 name=['commonNP','commonP'][card]
 lock=(R/f'card{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dst=R/(name+'.npz');sig=key()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 if dst.exists():
  assert np.load(dst)['sig']==sig;return
 w,g,f,t=load();xx,y=signals(w[f==0])
 B=solve(bank(xx if card==0 else xx[:,:,:1]),y,g[f==0]);B[:,1:]=0
 net=model();model28.prepare=projected
 out=np.empty((len(w),2,9));err=0.
 for k,h in enumerate([32,96]):
  for j in range(0,len(w),48):
   u=w[j:j+48,:64+h];out[j:j+48,k]=predict(net,u,name,B)
   if not j:
    b=u.copy();b[:,64:,-8:]+=np.arange(8)+33
    if card==1:b[:,64:,4:7]+=40
    err=max(err,abs(out[:len(u),k]-predict(net,b,name,B)).max())
    assert err<1e-7
  print(name,h,err,flush=True)
 assert np.isfinite(out).all()
 atomic(dst,t=t,pred=out,sig=sig,leak=err)
 print('COMPLETE',name)
if __name__=='__main__':run(int(sys.argv[1]))
