"""Recompute all peer scores when a measured temperature is changed."""
from fit27 import *
def evaluation():
 a=data();L=np.load(O/'reference.npz');j=L['j'];idx=np.searchsorted(np.load(O/'short.npz')['i'],j)
 valid=a['step'][j]>=51;cal=valid&(a['period'][j]==1);late=valid&(a['period'][j]==2)
 tr=np.load(S/'trials.npz');sel=np.flatnonzero(tr['a'][:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==s) for s in sel])
 q=np.searchsorted(j,tr['j'][ii])[:,144:288].ravel()
 assert (late[q]).all() and len(set(q))==4320
 return j,idx,cal,late,q
def scenarios():
 t=np.arange(96)+.5
 for kind,w in [('ramp',t/96),('step',np.ones(96)),('delay',t>=39),('rise16',np.minimum(t/16,1))]:
  for amp in ([2.,1.,.5,4.] if kind=='ramp' else [2.]):
   yield kind+str(int(amp*10)),amp*np.array([w[16:32].mean(),w[80:96].mean()])
def effects(steps):
 return (np.array([-1.,1.])[:,None,None,None]*steps[None,None,:,None]*(np.eye(8)-.125)[None,:,None,:]).reshape(16,2,8)
@torch.no_grad()
def do(card):
 lockfile=lock('stress'+str(card));start=time.time()
 net=model();tower=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
 tower.requires_grad_(False).eval();a,e,H,X,wid=load27()
 j,idx,cal,late,q=evaluation()
 for mnum,mode in enumerate(('inside','outside','small')):
  nets=[];old=[]
  key=sig(__file__,D/'fit27.py',*[R/(mode+str(s)+'.pt') for s in seeds])
  for seed in seeds:
   u=Readout(mode).cuda();z=torch.load(R/(mode+str(seed)+'.pt'),weights_only=True,map_location='cpu')
   u.load_state_dict(z['weights']);u.eval();nets.append(u)
   a0=np.load(R/(mode+str(seed)+'.npz'));assert a0['sig']==z['signature']
   old.append(a0['scale'])
  for tag,step in scenarios():
   ix=np.flatnonzero(late) if tag=='ramp20' else q
   src=idx[ix[card::2]]
   dest=R/(mode+'_'+tag+'_'+str(card)+'.npz')
   if dest.exists():
    assert np.load(dest)['sig']==key;continue
   inc=ten(effects(step))
   nxt=torch.as_tensor(src,device='cuda')
   result=[]
   for v in nxt.split(192):
    pos=(v[:,None]*2+torch.arange(2,device='cuda')).repeat(16,1).flatten()
    val=e[pos]+inc[:,None,:,:].expand(-1,len(v),-1,-1).reshape(-1,8)
    hr=H[pos];xr=X[pos]
    # Retain all seeds separately only for the main study.
    z=torch.stack([u(hr,xr,val,tower).reshape(16,len(v),2,8) for u in nets])
    if tag!='ramp20':z=z.mean(0,keepdim=True)
    result.append(z)
   tr=torch.cat(result,2).cpu().numpy()
   prior=np.stack(old)[:,src]
   if tag!='ramp20':prior=prior.mean(0,keepdims=True)
   error=max(abs(tr[:,i,:,:,i%8]-prior[:,:,:,i%8]).max() for i in range(16))
   assert error<.0002 and np.isfinite(tr).all()
   save(dest,sig=key,scale=tr,src=src,error=error)
   print(mode,tag,len(src),float(error),round(time.time()-start))
 print('COMPLETE',card)
if __name__=='__main__':do(int(sys.argv[1]))
