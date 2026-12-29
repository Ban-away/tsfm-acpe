from common46 import *
from core46 import paired,net21,torch
import time
@torch.inference_mode()
def main(card):
 key='shift'+str(card);guard=lock(key)
 assert not (R/(key+'.npz')).exists()
 d=np.load(R/'offset.npz')
 x=d['x'][:,:320,1:]-d['driver'][:,:320]
 m=net21(card);f=paired(m)
 original=np.load(R/'episodes.npz');sel=np.arange(0,len(original['p']),6000)
 val=original['x'][sel,:320,1:]-original['driver'][sel,:320]
 z,official=f(val,True)
 delta=abs(z-np.load(R/f'net{card}.npz')['val'][:,:,sel]).max()
 assert max(delta,official)<.003
 v=np.empty((2,2,len(x),30,3),'f')
 tic=time.monotonic()
 for i in range(0,len(x),48):
  a=f(x[i:i+48]);v[:,:,i:i+a.shape[2]]=a
  if i%2400==0:print(card,i,len(x),time.monotonic()-tic,flush=True)
 assert np.isfinite(v).all()
 save(key,val=v)
 write(key,[[card,len(x),delta,official]],'backbone windows prior_error official_error')
 print('done',card,len(x))
if __name__=='__main__':main(int(sys.argv[1]))
