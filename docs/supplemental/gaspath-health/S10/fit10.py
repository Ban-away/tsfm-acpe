from data10 import *
import torch
torch.set_num_threads(1)
grid=np.array([2,4,8,12,16,20,24,32,40,48,56,64,80,96])
modes=['vanilla0','directed0','directed3','directed7','directed14','all7','replace7']
lam=10.**np.arange(-6,1)
def phys(X,j):
 v=X[:,:,0:2];base=X[:,56:64].mean(1)
 d=(v[:,64:65+j]-base[:,None,:2])/200
 c,p=d[:,-1].T
 b=(base[:,1]-3800)/1200;t=(base[:,2]-28)/9;q=base[:,3]-100
 age=j/32
 a=[c,p,c*age,c*age**2,abs(c)*age,c*age*b,c*age*t,c*age*q,p*b,p*t,p*q]
 for tau in [4,12,32,64]:
  w=np.exp(-np.arange(j,-1,-1)/tau)*(1-np.exp(-1/tau))
  a.extend(np.sum(d*w[None,:,None],1).T)
 a.extend([(base[:,1]-v[:,32:56,1].mean(1))/200,(base[:,0]-base[:,1])/200,X[:,64+j,2]-base[:,2],X[:,64+j,3]-base[:,3]])
 return np.stack(a,1)
def align(h):
 ids,X,Y,seg,masks=view(h)
 ss=grid[grid<=h]
 z=np.stack([phys(X,j) for j in ss],1)
 hist=np.stack([X[:,64+j-47:65+j] for j in ss],1)
 hist=hist-hist[:,:,-1:]
 return ids,ss,seg,masks,Y[:,ss],z,hist.reshape(len(X),len(ss),-1)
def train(h):
 guard=lock('train'+str(h))
 path=R/f'fit{h}.npz'
 sig=hashlib.sha256(Path(__file__).read_bytes()+(D/'encode10.py').read_bytes()+(D/'data10.py').read_bytes()+raw.tobytes()).hexdigest()
 if path.exists():
  assert np.load(path)['sig'].item()==sig;return
 ids,ss,g,(tr,ca,te),Y,P,H=align(h)
 def gpu(a):return torch.as_tensor(a,dtype=torch.float64,device='cuda')
 def standard(v):
  z=v.reshape(-1,v.shape[-1])
  sub=v[tr].reshape(-1,v.shape[-1])
  a=np.clip((z-sub.mean(0))/sub.std(0).clip(1e-6),-10,10)
  return gpu(a/np.sqrt(a.shape[-1]))
 p=standard(P);p=torch.cat([p,torch.ones_like(p[:,:1])],1)
 mask=torch.as_tensor(np.repeat(tr,len(ss)),device='cuda')
 _,inv,cnt=np.unique(g[tr],return_inverse=True,return_counts=True)
 wt=gpu(np.repeat(1/cnt[inv],len(ss)));wt=wt/wt.sum()
 y=gpu(Y[tr].reshape(-1,4))
 def predict(F):
  train=F[mask];G=train.T*wt
  gram=G@train
  mats=gram[None]+torch.eye(len(G),device='cuda',dtype=F.dtype)[None]*gpu(lam)[:,None,None]
  W=torch.linalg.solve(mats,(G@y)[None].expand(len(lam),-1,-1))
  pred=(F@W).cpu().numpy().reshape(len(lam),len(Y),len(ss),4)
  assert np.isfinite(pred).all()
  err=np.abs(pred[:,ca]-Y[ca]).mean(2).transpose(1,0,2)
  score=meanby(err,g[ca]).mean(0)
  return pred,score.argmin(0)
 vals={};stats=[]
 def record(name,z,ref=None):
  pred,idx=predict(z)
  def take(i):return np.stack([pred[r,:,:,k] for k,r in enumerate(i)],2)
  vals[name]=take(idx)
  if ref is not None:vals['tied_'+name]=take(ref)
  stats.append([h,name,*lam[idx]])
  return idx
 record('phys',p)
 record('raw',torch.cat([p,standard(H)],1))
 for rd in range(4):
  a=np.load(R/f'enc{rd}.npz')
  assert a['batch']<.01 and a['err']<.002
  lookup=np.full((len(raw),97),-1,int)
  i,j=a['rows'].T
  lookup[a['ids'][i],j]=np.arange(len(i))
  pos=lookup[ids[:,None],ss[None,:]]
  assert (pos>=0).all() and np.unique(pos).size==pos.size
  ref=None
  for mode in modes:
   out=record('r'+str(rd)+'_'+mode,torch.cat([p,standard(a[mode][pos])],1),ref)
   if ref is None:ref=out
  print('done',h,rd)
 pd.DataFrame(stats,columns='seconds method corrected_speed pressure temp trimmed'.split()).to_csv(D/f'lambda{h}.csv',index=False)
 atomic(path,ids=ids,ss=ss,sig=sig,**vals)
 print('COMPLETE',h)
if __name__=='__main__':train(int(sys.argv[1]))
