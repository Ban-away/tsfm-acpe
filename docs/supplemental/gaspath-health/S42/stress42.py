"""Physical-unit interventions. The initial reference must not overlap the altered history."""
from relation42 import *
from affine42 import fit_ridge
@torch.inference_mode()
def main():
 d=data();x=d['x'];g=d['g']
 # Only use histories fully after the 6 h anchor. Four positions per segment, equally spaced.
 ids=[]
 for k in range(45,75):
  j=np.flatnonzero((g==k)&(d['pos']>=27))
  assert len(j)>=4
  ids.extend(j[np.linspace(0,len(j)-1,4,dtype=int)])
 ids=np.array(ids);assert len(np.unique(ids))==120
 z=x[ids];scale=torch.tensor(np.median(x[d['p']==0].std(1),0),device='cuda',dtype=torch.float32)
 net=net21(0);extras={}
 for method in ['hidden','relative','inside','link','self','uniform']:
  models=[]
  for seed in seeds:
   rel=method in ('link','self','uniform')
   model=(Bridge(method) if rel else Read(method)).cuda()
   path=R/(f'rel_pre_{method}_{seed}.pt' if rel else f'adapter0_{method}_{seed}.pt')
   model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));models.append(model.eval())
  extras[method]=models
 ridges=[fit_ridge(d,j)[0] for j in [False,True]]
 def predict(z):
  out={'ridge_full':ridges[0](z)[None],'ridge_diff':ridges[1](z)[None]}
  out['ewma']=np.repeat(np.average(z,axis=1,weights=.5**np.arange(47,-1,-1))[:,None],3,1)[None]
  a,u,s,v=run(net,z)
  out['native']=unpack(v).cpu().numpy()[None]
  ds=descriptor(torch.as_tensor(z,device='cuda',dtype=torch.float32),scale)
  for name,models in extras.items():
   out[name]=np.stack([(m(net,a,u,s) if isinstance(m,Bridge) else m(net,a,u,s,ds)).cpu().numpy() for m in models])
  return out
 original=predict(z)
 tr=np.load(R/'train0.npz')
 assert abs(original['native'][0]-np.load(R/'cache0.npz')['median'][ids]).max()<1.e-3
 for method in extras:
  for i,seed in enumerate(seeds):
   y=tr[f'{method}_{seed}'] if method in ('hidden','relative','inside') else np.load(R/f'rel_pre_{method}_{seed}.npz')['y']
   assert abs(original[method][i]-y[ids]).max()<.001
 rows=[]
 for length in (48,6):
  for k,amp in enumerate([2.,20.,2.]):
   res={m:[] for m in original}
   for sign in (-1,1):
    new=z.copy();new[:,-length:,k]+=sign*amp;out=predict(new)
    for label,v in out.items():res[label].append((v-original[label])/(sign*amp))
   for name,arr in res.items():
    dif=np.concatenate(arr,0)
    for j,h in enumerate([1,3,6]):
     a=dif[:,:,j,k].ravel();held=abs(a-1);reversed_=abs(a)
     assert np.min(held+reversed_)>=.99999
     rows.append([name,length*10,'TNP'[k],h,len(ids),a.mean(),np.quantile(a,.05),np.quantile(a,.95),held.mean(),held.max(),reversed_.mean(),(held.mean()+reversed_.mean())/2,*np.mean(abs(dif[:,:,j,:]*amp),axis=(0,1))])
 table('stress',rows,'method minutes channel hour windows retained q05 q95 sustained_error worst_sustained reversion_error balanced_error abs_T abs_N abs_P')
if __name__=='__main__':main()
