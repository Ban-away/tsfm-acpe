from net23 import model,infer,torch
from fit23 import *
def tensor(x):
 return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def tune(m,a,h):
 ff=m.encoder.block[-1].layer[2]
 k=h//16;ix=select(a,h);w,g,f,y,X=setup(a,ix,h)
 n=len(ix)
 A=np.load(R/'triple.npz');B=np.load(R/'flat.npz')
 assert np.array_equal(A['t'],a['t']) and np.array_equal(B['t'],a['t'])
 H=tensor(A['hidden'][ix,:k]);H0=tensor(B['hidden'][ix,:k])
 loc,scale=m.instance_norm(tensor(w[:,:64,9]-w[:,56:64,9].mean(1,keepdims=True)))[1]
 def decode(hid,sel):
  v=m.encoder.final_layer_norm(ff(hid))
  q=m.output_patch_embedding(v).reshape(len(v),k,-1,16)[:,:,list(m.chronos_config.quantiles).index(.5)]
  return m.instance_norm.inverse(q,(loc[sel,None],scale[sel,None])).mean(2)
 allf=f>=0;tr=f==0
 base=decode(H,allf)
 err=abs(base.cpu().numpy()-A['values'][ix,:k,2]).max()
 print('decode max',err,'events',n,'fit',tr.sum());assert err<.003
 z=ff.layer_norm(H);z0=ff.layer_norm(H0)
 T=tensor(y[tr,:,2]);wt=tensor(groupwt(g[tr]))[:,None]/k
 orig=load(a,'triple',ix,h);rows=[];allpred={}
 for seed in [23,71,113]:
  pool=np.flatnonzero(tr)
  rng=np.random.default_rng(seed)
  wrong=np.array([rng.choice(pool[g[pool]!=s]) for s in g])
  for mode,drive in [('difference',z-z0),('plain',z),('unpaired',z-z0[wrong])]:
   torch.manual_seed(seed)
   net=torch.nn.Sequential(torch.nn.Linear(768,4,bias=False),torch.nn.Tanh(),torch.nn.Linear(4,768,bias=False)).cuda()
   torch.nn.init.zeros_(net[2].weight)
   assert sum(p.numel() for p in net.parameters())==6144 and net(drive).abs().max()==0
   optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
   Htrain=H[tr];Ztrain=drive[tr]
   for j in range(80):
    optim.zero_grad(set_to_none=True)
    phat=decode(Htrain+net(Ztrain),tr)
    loss=(torch.nn.functional.smooth_l1_loss(phat,T,beta=.3,reduction='none')*wt).sum()
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    optim.step()
   with torch.no_grad():
    v=decode(H+net(drive),allf).cpu().numpy()
    assert torch.max(abs(net(z-z)))==0
   val,la=ridge(np.concatenate([X[0],v[:,:,None]],2),y[:,:,2],g,f)
   key=mode+str(seed);allpred[key]=val
   path=R/('weights_'+str(h)+'_'+key+'.pt')
   torch.save(net.state_dict(),path)
   for label,flag in [('fit',tr),('late',f==2),('prior',(f==2)&(history(w)[:,0]==1)),('quiet',(f==2)&(history(w)[:,0]==0))]:
    mae=meanby(abs(val[flag]-y[flag,:,2]),g[flag]).mean()
    direct=meanby(abs(v[flag]-y[flag,:,2]),g[flag]).mean()
    rows.append([h,mode,seed,label,len(set(g[flag])),la,err,direct,mae])
   print(key,rows[-3][-1])
 write('adapt'+str(h),rows,'seconds mode seed cohort segments alpha replay_error direct mean')
 atomic(R/('tuned%d.npz'%h),idx=ix,**allpred)
def holdout(m,worker):
 b=dict(np.load(R/'hold_audit.npz'));ix=np.arange(worker,len(b['j']),2);w=b['w'][ix];rows={}
 for mode in ('flat','triple'):
  v=np.zeros((len(w),6))
  for j in range(6):
   for r in range(0,len(w),16):
    v[r:r+16,j]=infer(m,w[r:r+16,:80+16*j],mode)[0][:,2]
  rows[mode]=v
  print('hold',worker,mode)
 atomic(R/('natural_net%d.npz'%worker),idx=b['j'][ix],**rows)
def run(worker):
 guard=lock('adapt'+str(worker));m=model()
 h=(32,96)[worker]
 if not (R/('tuned%d.npz'%h)).exists():tune(m,arrays(),h)
 if not (R/('natural_net%d.npz'%worker)).exists():holdout(m,worker)
 print('COMPLETE',worker)
if __name__=='__main__':run(int(sys.argv[1]))
