from core33 import *
from reflect33 import mix,extract
from train33 import Write,decoder
from encode21 import torch,net21
from prepare33 import basis
@torch.no_grad()
def main(card):
 hold=lock('locked'+str(card));w=np.load(R/'third.npz');x=w['x']
 key=sig(__file__,R/'third.npz',D/'third.md',D/'train33.py',D/'reflect33.py',D/'core33.py')
 path=R/f'locked{card}.npz'
 if path.exists():
  assert str(np.load(path)['signature'])==key;return
 net=net21(card);native=decoder(net)
 q=coords(x.astype(float))[0];H=np.empty((len(x),768),'f');Y=np.empty((len(x),5),'f')
 vals={z:np.zeros_like(Y) for z in ('odd','quarter','wide','readout','even')}
 checks=[]
 for i in range(0,len(x),24):
  sl=slice(i,i+24)
  h,v,c,y,e=extract(net,q[sl]);k,v1,c1,y1,e1=extract(net,-q[sl])
  H[sl]=h[:,2];Y[sl]=y
  out=mix(net,h,k,v,c)
  for tag,z in out.items():vals[tag][sl]=z
  vals['readout'][sl]=(y-y1)/2;vals['even'][sl]=(y+y1)/2
  checks.append(max(e,e1))
  if i%6000==0:print(card,i,flush=True)
 assert max(checks)<.0005
 save('thirdstate'+str(card),H=H,Y=Y,**vals)
 t=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float32)
 HH=t(H);V=t(basis(x)[1])
 with np.load(R/f'cache{card}.npz') as c:probe=t(c['H'][:64,2])
 probev=t(np.load(R/'design.npz')['V'][:64])
 results={};logs=[];prior=np.load(R/'pred.npz')
 for mode in (['inside','outside'] if card else ['inside','sym','drive','outside','small']):
  for rate in [1,3]:
   for seed in [42,123,789]:
    tag=('r' if card else '')+mode+str(rate)+'_'+str(seed);model=Write(mode).cuda().eval()
    a=np.load(R/(tag+'.npz'));model.load_state_dict({k:t(a[k]) for k in model.state_dict()})
    source='filter' if mode=='small' else 'random' if card else 'prior'
    err=float((model(probe,probev,native)+t(prior[source][:64])-t(a['pred'][:64])).abs().max())
    assert err<.0005,err
    results[tag]=torch.cat([model(HH[j:j+768],V[j:j+768],native) for j in range(0,len(V),768)]).cpu().numpy()
    logs.append([tag,err,max(checks)])
 save('locked'+str(card),signature=key,**results)
 write('locked'+str(card),logs,'trial reproduction tail')
 print('complete')
if __name__=='__main__':main(int(sys.argv[1]))
