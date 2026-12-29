from stage34 import *
from encode21 import torch,net21
from core33 import coords
@torch.inference_mode()
def run(card):
 guard=lock('thermal'+str(card));file=R/f'thermal{card}.npz'
 key=sig(__file__,R/'sample.npz',D/'plan.md',D/'stage34.py')
 if file.exists():
  assert str(np.load(file)['signature'])==key
  print('existing');return
 d=dict(np.load(R/'sample.npz'));m=net21(card)
 device='cuda';tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
 q=list(m.chronos_config.quantiles).index(.5);layers=m.encoder.block
 assert m.chronos_config.use_reg_token and q==10 and len(layers)==12
 def embed(x):
  pt,mask,ls=m._prepare_patched_context(x,None)
  ft=m._prepare_patched_future(None,None,ls,6,len(x))[0]
  reg=m.shared(torch.full((len(x),1),m.config.reg_token_id,dtype=torch.long,device=device))
  return torch.cat([m.input_patch_embedding(pt),reg,m.input_patch_embedding(ft)],1),ls
 def sequence(z,p,first=0,last=12):
  # With distinct group ids the only visible value is the token itself.
  for j in range(first,last):
   layer=layers[j].layer
   z=layer[0](z,position_ids=p,attention_mask=z.new_zeros(1,1,1,z.shape[1]))[0]
   a=layer[1];b=a.self_attention
   z=z+b.o(b.v(a.layer_norm(z)))
   z=layer[2](z)
  return z
 def output(z,ls):
  h=m.encoder.final_layer_norm(z[:,-1]);u=m.output_patch_embedding(h).reshape(-1,21,16)[:,q]
  return m.instance_norm.inverse(u,ls).mean(-1)
 def direct(x):
  h,ls=embed(x);return output(sequence(h,tensor(np.arange(h.shape[1])[None])),ls)
 def native(x):
  return m(context=x,group_ids=torch.arange(len(x),device=device),num_output_patches=6).quantile_preds[:,q,-16:].mean(1)
 time=tensor(np.arange(27)[None])
 j=tensor(np.arange(16))
 masks={}
 for name,times in [('decay',[128,32]),('shorter',[64,16]),('longer',[256,64])]:
  masks[name]=torch.softmax((j[None]-15)*16/tensor(times)[:,None],dim=1)
 masks['halves']=torch.stack([(j<8).float(),(j>=8).float()])/8
 masks['reverse']=masks['decay'].flip(1)
 masks['one']=masks['decay'].mean(0,keepdim=True)
 def aggregate(old,new,mask,ls,first):
  k=mask@old
  pos=torch.cat([(mask@j)[None],time[:,16:]],1)
  return output(sequence(torch.cat([k,new],1),pos,first),ls)
 def predict(x):
  h,ls=embed(x);assert h.shape[1]==27
  old=sequence(h[:,:16],time[:,:16],last=6)
  new=sequence(h[:,16:],time[:,16:],last=6)
  out={'whole':output(sequence(h,time),ls),
       'split':output(sequence(torch.cat([old,new],1),time,6),ls),
       'scaled':output(sequence(new,time[:,16:],6),ls)}
  for name,mask in masks.items():out[name]=aggregate(old,new,mask,ls,6)
  out['input']=aggregate(h[:,:16],h[:,16:],masks['decay'],ls,0)
  out['late']=aggregate(sequence(old,time[:,:16],6,9),sequence(new,time[:,16:],6,9),masks['decay'],ls,9)
  return out
 w=d['w'];z=history(w)
 probe=tensor(z[:4].reshape(-1,320))
 rep=predict(probe);solo=predict(probe[:1])
 errors=[(rep['whole']-native(probe)).abs().max().item(),(direct(probe[:,-64:])-native(probe[:,-64:])).abs().max().item(),
         max(abs((rep[k][0]-solo[k][0]).item()) for k in rep)]
 assert max(errors)<.001,errors
 print('check',errors,flush=True)
 x=np.zeros((len(w),160,4))
 x[:,:,0]=w[:,256:,0]-w[:,312:320,0].mean(1,keepdims=True)
 x[:,:64,3]=w[:,256:320,1]-w[:,312:320,1].mean(1,keepdims=True)
 v=coords(x.astype('f').astype(float))[0];p=d['p']
 t=np.load('runs/s32_codex/thermal%d.npz'%card)['delta'][:,::2]
 ck=abs(direct(tensor(v[:24].reshape(-1,64))).cpu().numpy().reshape(24,5)-t[d['ix'][:24]]).max()
 assert ck<.001,ck
 prior=np.empty((len(w),5),'f');prior[p<3]=t[d['ix'][p<3]]
 fourth=v[p==3];prior[p==3]=np.vstack([direct(tensor(fourth[l:l+32].reshape(-1,64))).cpu().numpy().reshape(-1,5) for l in range(0,len(fourth),32)])
 results={k:np.empty((len(w),3),'f') for k in rep}
 for i in range(0,len(z),48):
  u=tensor(z[i:i+48].reshape(-1,320))
  out=predict(u)
  for k,b in out.items():results[k][i:i+48]=b.cpu().numpy().reshape(-1,3)
  if i%4800==0:print(card,i,flush=True)
 assert all(np.isfinite(a).all() for a in list(results.values())+[prior])
 assert abs(results['whole']-results['decay']).mean()>1e-8
 save('thermal'+str(card),prior=prior,signature=key,**results)
 write('gpu'+str(card),[[card,len(w),*errors,ck,abs(results['whole']-results['decay']).mean()]],'random windows native_long native_short isolation oldcheck shift')
 print('complete')
if __name__=='__main__':run(int(sys.argv[1]))
