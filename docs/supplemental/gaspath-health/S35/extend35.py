"""Only encode the extra short segments. Definitions retained from S34/network34.py."""
from common35 import *
from stage34 import history
from core33 import coords
from encode21 import torch,net21
@torch.inference_mode()
def run(card):
 guard=lock('extra'+str(card));file=R/f'extra{card}.npz'
 key=sig(__file__,R/'bench.npz',D/'common35.py',Path('reports/s34_codex/network34.py'))
 if file.exists():
  assert str(np.load(file)['key'])==key
  print('existing');return
 d=data();m=net21(card)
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
 xx=d['x'];sel=d['p']==3
 check=np.r_[np.arange(12),np.flatnonzero(sel)]
 w=xx[check][:,:,[0,3]]
 z=history(w)
 v=coords(xx[check,256:].astype(float))[0]
 prior=np.vstack([direct(tensor(v[j:j+32].reshape(-1,64))).cpu().numpy().reshape(-1,5) for j in range(0,len(v),32)])
 results={'prior':prior}
 for i in range(0,len(z),48):
  out=predict(tensor(z[i:i+48].reshape(-1,320)))
  for k in ['whole','split','decay','scaled']:
   if k not in results:results[k]=np.zeros((len(z),3),'f')
   results[k][i:i+48]=out[k].cpu().numpy().reshape(-1,3)
 prev=np.load(f'runs/s34_codex/thermal{card}.npz')
 checks=[]
 for k,a in results.items():
  err=abs(a[:12]-prev[k][:12]).max()
  print(k,err)
  assert err<.001 and np.isfinite(a).all()
  checks.append([card,k,len(a)-12,err])
 save('extra'+str(card),key=key,**{k:v[12:] for k,v in results.items()})
 write('extra'+str(card),checks,'random method added max_error')
 print('complete')
if __name__=='__main__':run(int(sys.argv[1]))
