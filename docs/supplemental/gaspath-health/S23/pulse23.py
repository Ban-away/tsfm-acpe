from assess23 import *
from abrupt22 import local,pulse,calc
def main():
 guard=lock('pulse')
 bg=[];sim=[];records=[]
 for h in (32,96):
  a,ix,w,g,f,y,X,p=samples(h)
  k=h//16;tr=f==0;c=f==1;b=f==2
  loc=local(w);d0=pulse(loc)
  P=correction(k,.2)
  for m in ['physics','triple','power']:
   e=np.delete(unpack(y)-unpack(p[m]),2,axis=2)
   v=vec(P@e);mu=np.median(v[tr],0);sd=np.maximum(1.4826*np.median(abs(v[tr]-mu),axis=0),[.1,.01]+[.01]*9)
   q=score((v-mu)/sd)
   sc=calc([q,d0])
   ref=np.array([quantile(o,g[c],.90) for o in sc[c].T])
   limit=quantile((sc[c]/ref).max(1),g[c],.95)
   cut=ref*limit;orig=(sc>cut).any(1)
   bg.append([h,m,*cut,meanby(orig[c],g[c]).mean(),meanby(orig[b],g[b]).mean(),*meanby(sc[b]>cut,g[b]).mean(0)])
   for onset in ([0,17,49] if h==96 else [0,9]):
    for rise in (0,h-onset):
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
        L=pulse(loc[b]+sign*sig[:,None]*d[:,None,:])
        pos=np.column_stack([(sign*s[:,:,2]>cut[1]).any(1),(sign*L>cut[2]).any(1)])
        neg=(sign*s[:,:,2]<-cut[1]).any(1)|(sign*L< -cut[2]).any((1,2))
        good=(pos==target).all(1)&~neg&~orig[b]
        ok.append(good)
      a1=meanby(np.mean(ok,0),g[b])
      sim.append([h,m,onset,rise,cat,a1.mean()])
      if cat=='single' and rise==0:
       for j,v1 in enumerate(meanby(np.array(ok).reshape(8,2,-1).mean(1).T,g[b]).mean(0)):
        records.append([h,m,onset,j+1,v1])
  print('done',h)
 write('pulse_bg',bg,'seconds model mechanical_cut common_cut local_cut calibration late mechanical common local')
 write('pulse',sim,'seconds model onset rise family exact')
 write('pulse_probes',records,'seconds model onset probe exact')
 print('COMPLETE')
if __name__=='__main__':main()
