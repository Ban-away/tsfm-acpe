"""One source clock. Recompute the drifting histories, reuse unchanged plateau inputs."""
from second30 import infer
from joint30 import Layer,Info,torch,ten
from seconds_data30 import *
from replay30 import Design
from fit23 import setup,ridge,features
from base22 import channels
from net23 import model
def reference(a,s,Y,base):
 w,g,f,y,X=setup(a,np.arange(len(Y)),96)
 z=X[0][:,[1,5]];target=y[:,[1,5],2]
 assert abs(target[:,1]-Y).max()<1.e-7
 v,reg=ridge(z,target,g,f)
 orig=abs(v[:,1]-base).max()
 assert orig<1.e-5,orig
 def changed(w):
  x=channels(w);x=x-x[:,56:64].mean(1,keepdims=True)
  return features(w,x)[0][:,5]
 tr=f==0
 _,it,n=np.unique(g[tr],return_inverse=True,return_counts=True)
 wt=np.repeat(1/n[it]/len(n)/2,2)
 u=z[tr].reshape(len(wt),-1);m=wt@u;sd=np.sqrt(wt@((u-m)**2)).clip(1.e-5);r=(u-m)/sd
 coeff=np.linalg.solve((r.T*wt)@r+reg*np.eye(r.shape[1]),(r.T*wt)@target[tr].ravel())/sd
 assert abs((z[:,1]-m)@coeff+wt@target[tr].ravel()-base).max()<1.e-5
 return orig,lambda w: (changed(w)-m)@coeff+wt@target[tr].ravel()
@torch.no_grad()
def main(worker):
 lock=guard('timeline'+str(worker))
 tag=sig(__file__,D/'timeline.md',D/'joint30.py',D/'seconds_data30.py',*[R/f'j_paired_{k}.pt' for k in seeds])
 if (R/f'timeline{worker}.npz').exists():
  assert np.load(R/f'timeline{worker}.npz')['sig']==tag;print('cached');return
 info=Info();a,s,Y,base,H,p=build();x=Design(data())
 orig,fn=reference(a,s,Y,base)
 models=[]
 for k in seeds:
  m=Layer('paired').cuda().eval()
  q=torch.load(R/f'j_paired_{k}.pt',map_location='cpu',weights_only=True)
  assert q['sig']==info.tag;m.load_state_dict(q['weights']);models.append(m)
 net=model();ii,g,prof,hist=x.rows[72];indices=x.j[ii];loc=np.searchsorted(a['i'],indices)
 assert np.array_equal(a['i'][loc],indices)
 end=a['end'][indices]
 assert np.all(np.diff(end,axis=1)==1800)
 sg=(-1,1)[worker];amp=2.*sg
 step=np.arange(1800)+.5
 whole=np.clip((np.arange(144)[:,None]*1800+step)/(72*3600),0,1)
 assert np.max(abs(whole.mean(1)-prof[:144]))<1.e-10
 ids=loc[:,:144].ravel();assert len(np.unique(ids))==len(ids)
 first=np.repeat(end[:,0]-1800,144);b=a['w'][ids].copy()
 delta=(a['t'][ids,None]+np.arange(-64,96)+.5-first[:,None])*(amp/(72*3600))
 assert abs(delta).max()<2. and np.min(delta*sg)>0
 b[:,:,9:]+=delta[:,:,None]
 idx=ten(ids).long()
 before=Y[ids];after=b[:,-16:,9].mean(1)-b[:,56:64,9].mean(1)
 diff=abs((after-before)-92*amp/(72*3600)).max()
 assert diff<1.e-7
 target=fn(b);rawval=np.mean([np.load(R/f'j_paired_{k}.npz')['delta'][ids].astype(float) for k in seeds],axis=0)
 raw=before-base[ids]-rawval
 # The paired path reads drivers and latent differences. The auxiliary context is only used by the MLP control.
 state=info.h[idx].clone()
 for j in range(0,len(ids),48):
  sl=slice(j,j+48)
  for col,name in enumerate(('power','flat')):
   _,hh=infer(net,b[sl],name)
   info.h[idx[sl],col]=ten(hh)
  if j%1536==0:print('replayed',worker,j,flush=True)
 result=after-target-torch.stack([m(info,idx) for m in models]).double().mean(0).cpu().numpy()
 hidden=abs(info.h[idx]-state).amax((1,2)).cpu().numpy()
 hold=loc[:,144:288].ravel()
 err=0.
 for j in range(0,len(hold),512):
  sl=hold[j:j+512];u=a['w'][sl].copy();u[:,:,9:]+=amp
  z=channels(u)-channels(u[:,56:64]).mean(1,keepdims=True)
  v=channels(a['w'][sl])-channels(a['w'][sl,56:64]).mean(1,keepdims=True)
  err=max(err,abs(z-v).max(),abs(fn(u)-base[sl]).max())
 v=hold[::32];u=a['w'][v].copy();u[:,:,9:]+=amp
 for i in range(0,len(u),48):
  for col,name in enumerate(('power','flat')):
   _,hh=infer(net,u[i:i+48],name)
   err=max(err,abs(hh-H[v[i:i+48],col]).max())
 assert err<.0002,(err,diff)
 p=abs(result-raw)
 write('timeline'+str(worker),[[sg,len(ids),len(hold),len(v),orig,diff,err,*np.quantile(p,[.5,.95,.99,1]),max(hidden)]],'sign changed constant sampled original target_error plateau median p95 p99 maximum hidden')
 cache('timeline'+str(worker),sig=tag,ids=ids,raw=raw,new=result,shift=amp,profile=prof)
 print('COMPLETE timeline',worker)
if __name__=='__main__':main(int(sys.argv[1]))
