"""Inject a replacement at the actual last FFN, compare cached forward and replay."""
from block30 import *
from fit30 import modelkey
@torch.inference_mode()
def run(worker):
 lock=guard('probe'+str(worker));d=data();c=Context(d,0)
 rows=[];jj=targets(d);idx=np.arange(worker,len(jj),12)
 for seed in seeds:
  m=SplitBlock('split').cuda().eval()
  x=torch.load(R/(modelkey('split',seed)+'.pt'),weights_only=True,map_location='cpu')
  assert x['sig']==c.tag;m.load_state_dict(x['weights'])
  results=dict(np.load(R/(modelkey('split',seed)+'.npz')))
  check=[]
  for group in np.array_split(idx,(len(idx)+95)//96):
   j=ten(jj[group]);i=j[:,None]+c.lag
   seq=m.condition_chunk(c,torch.cat([j[:,None],i,c.ref[c.gid[j]]],1))
   k=seq[:,1:49];q=seq[:,0]-seq[:,49:].mean(1)
   z=project(k,m.tau);G=z.transpose(1,2)@z/48+.1*torch.eye(4,device=j.device)
   a=torch.linalg.solve(G.double(),q.double()[:,:,None]).float().squeeze(2)
   ctx=torch.cat([c.dx[j],q,a*.1],1)
   dh=.1*c.scale*m.up(m.down(ctx).tanh())
   inp=d['h'][jj[group]]
   def insert(layer,args):
    v=args[0].clone();assert v.shape==(3*len(j),4,768)
    v[::3,-1]+=dh
    return (v,)+args[1:]
   handle=c.net.encoder.block[-1].layer[2].register_forward_pre_hook(insert)
   try:out=encode(c.net,inp-inp[:,-1:],True)
   finally:handle.remove()
   result=m.local(ctx)+m.read(out)
   h=bound((z@a[:,:,None]).squeeze(2)*result[:,1:].sigmoid()/48,'main')
   o=result[:,0]+(h*c.e[i]).sum(1)
   p=ten(results['main_b'][group])+(ten(results['main_w'][group])*c.e[i]).sum(1)
   # Inject into past and current temperatures without changing condition inputs.
   ramp=1+torch.arange(-48,0,device=j.device)/144
   plateau=abs((h*(c.e[i]+2)).sum(1)-(h*c.e[i]).sum(1))
   trend=abs((h*(c.e[i]+2*ramp)).sum(1)-(h*c.e[i]).sum(1))
   ref=ten(results['main_e'][group])
   instant=abs((c.e[j]+2-o)-ref-2)
   removed=abs((h*(c.e[i]+2*(torch.arange(48,device=j.device)<24))).sum(1)-(h*c.e[i]).sum(1))
   check.append([abs(o-p).max().item(),abs(h-ten(results['main_w'][group])).max().item(),
     plateau.max().item(),trend.max().item(),instant.max().item(),removed.max().item()])
  a=np.max(check,0)
  assert max(a[:5])<.0002 and a[-1]<=.4001,a
  rows.append([seed,len(idx),*a]);print(rows[-1],flush=True)
 write('probe'+str(worker),rows,'seed points rebuild weight plateau ramp new_point withdrawal')
 print('COMPLETE probe',worker)
if __name__=='__main__':run(int(sys.argv[1]))
