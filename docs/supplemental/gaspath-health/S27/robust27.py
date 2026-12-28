"""Additional hypothesis: a second displaced probe inflates unprotected peer scales.
Only the observation contribution changes. Frozen forecast and trained weights stay fixed.
"""
from transfer27 import records,cases
from fit27 import *
from stress27 import evaluation
from torch.nn import functional as F
import fit27
def winsor(e):
 # Exclude i first, use a median of seven peers, then limit extreme observations.
 keep=(~torch.eye(8,device='cuda',dtype=torch.bool))
 v=e[:,None,:].expand(-1,8,-1)[:,keep].reshape(-1,8,7)
 dev=v-v.median(2,keepdim=True).values
 c=(1.4826*dev.abs().median(2,keepdim=True).values).hypot(torch.full_like(dev[:,:,:1],.08))*2.5
 dev=dev.clamp(-c,c);dev-=dev.mean(2,keepdim=True)
 tmp=e.new_zeros(len(e),8,8);tmp[:,keep]=dev.flatten(1)
 return tmp
def compute(H,e,members):
 u=H.reshape(-1,8,768)
 y=e.reshape(-1,8)
 result=[]
 for i in range(0,len(u),2048):
  s=slice(i,i+2048)
  rms=(.08**2+winsor(y[s]).square().sum(2)/7).sqrt()
  learned=torch.stack([r(u[s],None,y[s],tower) for r in members]).mean(0)
  result.append(torch.stack([rms,learned]))
 return torch.cat(result,1).reshape(2,-1,2,8)
@torch.inference_mode()
def run(card):
 global tower
 guard=lock('robust'+str(card));start=time.time()
 net=model();tower=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
 tower.requires_grad_(False).eval();members=[]
 for seed in seeds:
  m=Readout('inside').cuda();z=torch.load(R/('inside'+str(seed)+'.pt'),weights_only=True,map_location='cpu')
  m.load_state_dict(z['weights']);m.eval();members.append(m)
 fit27.peers=winsor
 j,idx,c,b,q=evaluation()
 a,e=source()
 # 160s study and non-overlapping grid are processed separately.
 for key in ('study','grid'):
  file=R/f'robust_{key}_{card}.npz'
  signature=sig(__file__,D/'fit27.py',*[R/('inside'+str(sd)+'.pt') for sd in seeds])
  if file.exists():
   assert np.load(file)['sig']==signature;continue
  if key=='study':
   sel=idx[card::2];assert np.array_equal(a['i'][sel],j[card::2])
   E=ten(e[sel]);H=torch.empty((len(sel),2,8,768),device='cuda')
   for k,h in enumerate([2,6]):
    for orig in [0,1]:
     loc=np.flatnonzero(sel%2==orig)
     H[loc,k]=ten(np.load(R/f'h{h}_{orig}.npz')['H'][sel[loc]//2])
   active=np.flatnonzero(b[card::2]);G=len(idx)
  else:
   aa,x,keep,short,gap=records()
   E=ten((x['y']-x['power'])[keep][card::2][:,[1,5],3:])
   H=ten(np.stack([np.load(R/f'transfer{k}_{card}.npz')['hidden'] for k in (2,6)],axis=1))
   active=np.arange(len(E));G=keep.sum()
  out={'clean':compute(H,E,members).cpu().numpy()}
  check=0.
  for tag,d0,K in cases(G):
   if tag not in ['full','pair','opposed']:continue
   if key=='study' and tag!='full':continue
   D0=ten(d0[card::2][active]);y=E[active];h=H[active]
   r=[]
   for probe,inc in enumerate(K):
    temp=y+D0[:,:,None]*ten(inc-inc.mean())
    scales=compute(h,temp,members).cpu().numpy()
    if tag=='full':
     check=max(check,float(abs(scales[:,:,:,probe%8]-out['clean'][:,:,:,probe%8][:,active]).max()))
    r.append(scales)
   out[tag]=np.stack(r,axis=1);print(key,tag,len(active),check,round(time.time()-start))
  assert check<.0002
  save(file,sig=signature,self_error=check,**out)
 print('COMPLETE',card)
if __name__=='__main__':run(int(sys.argv[1]))
