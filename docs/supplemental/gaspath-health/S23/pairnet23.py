from net23 import model,infer,torch
from fit23 import *
def pairs(a,h):
 i=select(a,h)
 delta=a['t'][i,None]-a['t'][None,:]
 ok=(delta>=32)&(delta<=64)&a['ok96'][None,:]&(a['g'][i,None]==a['g'][None,:])&(a['f'][i,None]>0)
 # Use the most recent other qualified start. A second 96s record supplies the last complete pre-step block.
 b=ok.any(1);j=len(ok[0])-1-ok[b,::-1].argmax(1)
 return i[b],j
def injection(w,delay,shape,cat,sign,probe):
 q=w.copy();s=np.arange(q.shape[1])[None,:]-64
 gain=((s+delay[:,None])/delay[:,None]).clip(0,1) if shape=='rise' else (s>=-delay[:,None]).astype(float)
 inc=2*sign*gain
 if cat=='common':q[:,:,-8:]+=inc[:,:,None]
 else:q[np.arange(len(q)),:,11+probe]+=inc
 q[:,:,9]=q[:,:,-8:].mean(2);q[:,:,10]=np.sort(q[:,:,-8:],axis=2)[:,:,1:-1].mean(2)
 return q
def run(worker):
 guard=lock('pnet'+str(worker));m=model();a=arrays()
 short,prev0=pairs(a,32);long,prev1=pairs(a,96)
 ix=np.union1d(short,long)
 probe=np.arange(len(ix))%8
 prev=np.zeros(len(ix),int)
 for z,j in [(short,prev0),(long,prev1)]:prev[np.searchsorted(ix,z)]=j
 delay=a['t'][ix]-a['t'][prev];counts=np.where(np.isin(ix,long),6,2)
 assert ((delay>=32)&(delay<=64)).all()
 for shape in ['step','rise']:
  for cat in ['common','single']:
   sign=(-1,1)[worker]
   path=R/('pair_'+shape+'_'+cat+str(worker)+'.npz')
   if path.exists():continue
   w=injection(a['w'][ix],delay,shape,cat,sign,probe)
   v=np.full((len(ix),6,11),np.nan)
   for k in range(1,7):
    j=np.flatnonzero(counts>=k)
    for x in range(0,len(j),16):
     b=j[x:x+16];v[b,k-1]=infer(m,w[b,:64+16*k],'triple')[0]
   atomic(path,idx=ix,prev=prev,probe=probe,v=v)
   print(shape,cat,sign,len(ix),counts.sum())
 print('COMPLETE')
if __name__=='__main__':run(int(sys.argv[1]))
