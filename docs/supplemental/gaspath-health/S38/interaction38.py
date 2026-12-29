"""Frozen S21 context encoding. Insert mixed group-attention differences inside block 6 or 12."""
from base21 import load
from encode21 import net21,torch
from pathlib import Path
import numpy as np,fcntl,hashlib,sys,time,os
D=Path('reports/s38_codex');R=Path('runs/s38_codex')
@torch.inference_mode()
def main(card,nfit=28):
 assert nfit in (13,18,23,28)
 tag=str(card) if nfit==28 else f'{card}_prefix{nfit}'
 f=(R/f'enc{card}.lock').open('a')
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert card in (0,1)
 sig=hashlib.sha256(Path(__file__).read_bytes()+(D/'protocol.md').read_bytes()).hexdigest()
 dest=R/f'enc{tag}.npz'
 if dest.exists():
  assert str(np.load(dest)['key'])==sig or (nfit==28 and str(np.load(dest)['key'])==(R/'original.sig').read_text().strip())
  return
 d=load()
 h=d['h'];z=d['z']
 assert np.allclose(h[:,-30:].mean(1),d['Z'])
 fit=d['period']==0
 assert np.allclose(z,(d['Z']-d['Z'][fit].mean(0))/d['Z'][fit].std(0))
 if nfit<28:
  begin=np.flatnonzero(d['step']==0)
  fit=d['Z'][:begin[nfit]];end=begin[nfit+5]
  h=h[:end];z=(d['Z'][:end]-fit.mean(0))/fit.std(0)
  assert np.allclose(z[:len(fit)].mean(0),0.,atol=1e-10) and np.allclose(z[:len(fit)].std(0),1.)
 h=h-h[:,-1:]
 old=np.load(f'runs/s21_codex/enc{card}.npz')['b'][:len(h)]
 m=net21(card);p=torch.arange(4,device='cuda')
 mask=torch.zeros(1,1,4,4,device='cuda').masked_fill((p[None,:]>p[:,None]),-torch.inf)
 gm=torch.zeros(1,1,3,3,device='cuda')
 t=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float32)
 def patch(x):
  tm=torch.arange(-64,0,device='cuda').float().expand_as(x)/m.chronos_config.time_encoding_scale
  return m.input_patch_embedding(torch.cat([v.reshape(-1,4,16) for v in (tm,x,torch.ones_like(x))],2))
 def encode(a,level):
  B=len(a);u=t(a).transpose(1,2).reshape(-1,64)
  first=patch(m.instance_norm(u)[0])
  # Constant work point relative to training means, on the same transform as normalized shapes.
  L=torch.asinh(t(level)).reshape(-1,1).expand_as(u)
  const=torch.zeros_like(u)
  states=torch.cat([first,patch(const),patch(L)],0)
  names=['original','flat','level'];ext=None
  def finish(x):return m.encoder.final_layer_norm(x[:, -1,0])
  for j,block in enumerate(m.encoder.block,1):
   tma,g,ff=block.layer
   y=tma(states,position_ids=p[None].float(),attention_mask=mask)[0]
   v=y.view(len(names),B,3,4,-1).transpose(2,3)
   def G(w):
    r=w.reshape(-1,3,w.shape[-1])
    return g.self_attention(g.layer_norm(r),mask=gm)[0].view_as(w)
   msg=G(v);o=v+msg
   if j in (6,12):
    U,V,W=v[:3];A,C,E=msg[:3]
    add=G(U+(W-V))-A
    mixed=add-(E-C)
    if j==6:
     # Swap the load and intake temperature work-point components only.
     shift=(W-V)[:,:,[1,0,2]]
     wrong=G(U+shift)-A-(G(V+shift)-C)
     extra=[mixed,.5*mixed,2*mixed,add,wrong]
     names+=['middle','half','twice','direct','swap']
     o=torch.cat([o,torch.stack([o[0]+s for s in extra])])
     ext=mixed[:,-1,0].clone()
    else:
     names+=['last'];o=torch.cat([o,(o[0]+mixed).unsqueeze(0)])
   states=ff(o.transpose(2,3).reshape(-1,4,o.shape[-1]))
  out=states.view(len(names),B,3,4,-1).transpose(2,3)
  r={k:finish(v) for k,v in zip(names,out) if k not in ['level','flat']}
  r['outside']=m.encoder.final_layer_norm(out[0,:,-1,0]+ext)
  return {k:v.cpu().numpy() for k,v in r.items()}
 ids=np.linspace(0,len(h)-1,11,dtype=int)
 probe=encode(h[ids],z[ids]);one=encode(h[ids[:1]],z[ids[:1]])
 iso=max(abs(probe[k][:1]-one[k]).max() for k in one)
 errs=[]
 for a,b in [(0*h[ids],z[ids]),(h[ids],0*z[ids])]:
  q=encode(a,b);errs.append(max(abs(q[k]-q['original']).max() for k in q if k not in ('direct','swap')))
 print('zero and isolation',errs,iso,flush=True)
 assert max(iso,*errs)<2.e-4
 outputs={k:np.empty_like(old) for k in probe if k!='original'}
 native=0.;start=time.time()
 for i in range(0,len(h),144):
  sl=slice(i,i+144);v=encode(h[sl],z[sl])
  native=max(native,float(abs(old[sl]-v.pop('original')).max()))
  for k,row in v.items():outputs[k][sl]=row
  if i==0 or i%4320==0:print(i,native,round(time.time()-start,1),flush=True)
 assert native<1.e-4 and all(np.isfinite(u).all() for u in outputs.values())
 delta=float(abs(outputs['middle']-old).mean())
 assert delta>0
 tmp=R/f'tmp{card}.npz';np.savez(tmp,key=sig,**outputs);tmp.replace(dest)
 (D/f'check{tag}.csv').write_text('random,windows,native,isolation,constant,zero_level,change\n'+','.join(map(str,[card,len(h),native,iso,*errs,delta]))+'\n')
 print('complete',card,native,delta,flush=True)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
