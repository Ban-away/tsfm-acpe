from common5 import *
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
D=Path('reports/s8_codex'); R=Path('runs/s8_codex')
t1,t2=np.load(O/'selected.npz')['cuts'][1:3]
train=last<t1;test=first>=t2
j=np.concatenate([np.linspace(u[0],u[-1],min(100,len(u)),dtype=int) for k in np.unique(s[test]) for u in [I[test&(s==k)]]])
def inputs(q):
 a=x[q]
 return np.column_stack([a,a[:,0]-a[:,1],a-x[q-1],a-x[q-5],a-x[q[:,None]-np.arange(1,6)].mean(1)])
ref=inputs(q[train])
h=torch.tensor(np.clip((inputs(q[j])-ref.mean(0))/np.maximum(ref.std(0),1e-5),-8,8),dtype=torch.float32)
rows=[]
for rd,enc in enumerate(['pre','rand']):
 z=torch.tensor(np.load(R/f'layers{rd}.npy',mmap_mode='r')[j].reshape(len(j),12,128),dtype=torch.float32)*np.sqrt(768.)
 for mode in ['branch','split']:
  for sd in [42,123,789]:
   name=f'full_{enc}_{mode}_{sd}'
   ck=torch.load(R/(name+'.pt'),map_location='cpu',weights_only=True)
   state=ck['net']
   def linear(key,u):return F.linear(u,state[key+'.weight'],state.get(key+'.bias'))
   a=F.silu(F.layer_norm(linear('proj.0',z),(32,),state['proj.1.weight'],state['proj.1.bias']))
   queries=linear('queries',h)[:,None]+state['offset']
   att=(torch.einsum('nkd,ntd->nkt',queries,linear('keys',a))/4+state['bias']).softmax(2)
   u=att@a
   def decode(i,k):
    return linear(f'heads.{i}.2',F.silu(linear(f'heads.{i}.0',torch.cat([h,u[:,k]],1))))
   mech=decode(1,1)
   if mode=='split':mech[:,1]=decode(1,3)[:,1]
   loc=decode(2,2)
   yp=torch.cat([decode(0,0),mech,loc-loc.mean(1,keepdim=True)],1).numpy()*np.array(ck['scale'])
   f=np.load(R/(name+'.npz'))
   prev=f['pred'][np.searchsorted(f['idx'],j)]
   delta=abs(yp-prev).max()
   assert np.allclose(yp,prev,atol=.0002,rtol=.00002),delta
   A=att.numpy()
   for k in range(A.shape[1]):
    v=by(A[:,k],s[j]).mean(0).reshape(3,4)
    dif=by(abs(A[:,k]-A[:,1]).sum(1)*.5,s[j]).mean()
    rows.append([enc,mode,sd,k,len(j),*v.sum(1),*v.sum(0),dif,delta])
t=pd.DataFrame(rows,columns='base style seed group n l3 l6 l12 t1 t2 t3 t4 tv_from_mechanical replication_error'.split())
t.to_csv(D/'attention.csv',index=False,float_format='%.9f')
print(t.groupby(['base','style','group'])[['l3','l6','l12','t4','tv_from_mechanical']].mean().round(4))
print('max error',t.replication_error.max())
