from cache33 import extract
from core33 import *
from encode21 import torch,net21
@torch.no_grad()
def mix(net,h,k,loc,scale):
 def out(z):
  y=net.encoder.final_layer_norm(net.encoder.block[-1].layer[2](z))
  return net.output_patch_embedding(y).reshape(-1,5,21,16)[:,:,10]
 t=lambda a:torch.as_tensor(a,dtype=torch.float32,device='cuda')
 h,k,loc,scale=map(t,(h,k,loc,scale));m=(h+k)/2;b=(h-k)/2
 y={}
 for lab,v in [('odd',1),('quarter',.25),('wide',1.5)]:
  z=(out(m+b*v)-out(m-b*v))/(2*v)
  y[lab]=(loc+scale*torch.sinh(z).mean(-1)).cpu().numpy()
 return y
def run(card):
 h=lock('reflect'+str(card));d=get();file=R/f'reflect{card}.npz'
 key=sig(__file__,D/'cache33.py',D/'core33.py',D/'reflect.md',R/f'cache{card}.npz')
 if file.exists():
  assert str(np.load(file)['signature'])==key;return
 x,_=coords(d['x'].astype(float))
 net=net21(card);s=dict(np.load(R/f'cache{card}.npz'));Y=s['Y']
 outs={z:np.zeros_like(Y) for z in ('odd','quarter','wide','readout','even')}
 checks=[]
 for i in range(0,len(x),24):
  sl=slice(i,i+24)
  k,v,c,y,e=extract(net,-x[sl])
  assert abs(v+s['L'][sl]).max()<.0001 and abs(c-s['C'][sl]).max()<.0001
  out=mix(net,s['H'][sl],k,-v,c)
  outs['readout'][sl]=(Y[sl]-y)/2
  outs['even'][sl]=(Y[sl]+y)/2
  if i%9600==0:
   rev=mix(net,k,s['H'][sl],v,c)
   checks.append(max(abs(rev[key]+out[key]).max() for key in out))
   print(card,i,checks[-1],flush=True)
  for tag,val in out.items():outs[tag][sl]=val
 assert max(checks)<.0005 and all(np.isfinite(v).all() for v in outs.values())
 save('reflect'+str(card),**outs,signature=key)
 write('reflect'+str(card),[[card,len(Y),max(checks),np.mean(abs(outs['odd']-outs['readout']))]],'random windows sign_error readout_change')
 print('complete')
if __name__=='__main__':run(int(sys.argv[1]))
