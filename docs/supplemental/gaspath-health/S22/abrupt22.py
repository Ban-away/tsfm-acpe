from monitor22 import *
def local(w):
 t=w[:,:, -8:]
 return np.lib.stride_tricks.sliding_window_view(t[:,60:],8,axis=1)
def pulse(u):
 v=u[...,4:].reshape(*u.shape[:-1],2,2).mean(-1)-u[...,:4].mean(-1,keepdims=True)
 v-=np.median(v,axis=-2,keepdims=True)
 return np.where(v[...,0]*v[...,1]>0,np.sign(v[...,0])*np.min(abs(v),-1),0)
def calc(x):
 return np.stack([abs(x[0][...,:2]).max((-2,-1)),abs(x[0][...,2]).max(-1),abs(x[1]).max((-2,-1))],-1)
def main():
 guard=lock('transition')
 h=96;ids,w,z,y,g,f=get(h);k=h//16;tr=f==0;c=f==1;b=f==2
 out=np.load(R/'all96.npz')
 loc=local(w);d0=pulse(loc)
 perf=[];sim=[];refs=[];pre=[]
 for m in ['physics','multi_full0','multi_power0']:
  e=np.delete(unpack(y)-unpack(out[m]),2,axis=2)
  P=correction(k,.2)
  a=vec(P@e);mu=np.median(a[tr],0);sd=np.maximum(1.4826*np.median(abs(a[tr]-mu),axis=0),[.1,.01]+[.01]*9)
  q=score((a-mu)/sd)
  for opt in ['block','pulse']:
   sc=calc([q,d0 if opt=='pulse' else q[:,:,3:]])
   ref=np.array([quantile(o,g[c],.90) for o in sc[c].T])
   limit=quantile((sc[c]/ref).max(1),g[c],.95)
   cut=ref*limit;orig=(sc>cut).any(1)
   refs.append([m,opt,*cut,meanby(orig[c],g[c]).mean(),meanby(orig[b],g[b]).mean(),*meanby(sc[b]>cut,g[b]).mean(0)])
   for onset in [0,17,49]:
    for rise in (0,4,16,96-onset):
     v=np.arange(h)+.5-onset
     wave=(v>0).astype(float) if not rise else np.clip(v/rise,0,1)
     d=np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(4),wave],8)
     block=P@wave.reshape(k,16).mean(1)
     for cat in ['common','single','mixed']:
      ok=[]
      for i in range(1 if cat=='common' else 8):
       sig=np.zeros(8)
       if cat!='single':sig+=2
       if cat!='common':sig[i]+=2
       target=np.r_[cat!='single',np.arange(8)==(i if cat!='common' else -1)]
       for sign in (-1,1):
        diff=sign*block[:,None]*np.r_[0,0,sig][None,:]
        s=score((vec((P@e[b])+diff)-mu)/sd)
        L=pulse(loc[b]+sign*sig[:,None]*d[:,None,:]) if opt=='pulse' else s[:,:,3:]
        pos=np.column_stack([(sign*s[:,:,2]>cut[1]).any(1),(sign*L>cut[2]).any(1)])
        neg=(sign*s[:,:,2]<-cut[1]).any(1)|(sign*L< -cut[2]).any((1,2))
        good=(pos==target).all(1)&~neg&~orig[b]
        ok.append(good)
      a1=meanby(np.mean(ok,0),g[b])
      sim.append([m,opt,onset,rise,cat,a1.mean()])
      if cat=='single' and rise==0:
       for j,v1 in enumerate(meanby(np.array(ok).reshape(8,2,-1).mean(1).T,g[b]).mean(0)):
        perf.append([m,opt,onset,j+1,v1])
 # A constant offset present throughout context and response cancels identically.
 for tag in ('single','common'):
  test=w.copy()
  if tag=='common':test[:,:,-8:]+=2
  if tag=='single':test[:,:,-1]+=2
  u=channels(test);u-=u[:,56:64].mean(1,keepdims=True)
  pre.append([tag,abs(u-z).max(),abs(pulse(local(test))-d0).max()])
 assert max(max(x[1:]) for x in pre)<1e-8
 write('abrupt_background',refs,'model local mechanical_cut mean_cut local_cut calibration late mechanical common local_alert')
 write('abrupt',sim,'model local onset rise target exact')
 write('abrupt_probe',perf,'model local onset probe exact')
 write('initial',pre,'condition centered_error pulse_error')
if __name__=='__main__':main()
