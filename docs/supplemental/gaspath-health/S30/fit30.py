from block30 import *
import time
def jobs():
 return [(mode,rd if mode=='random' else 0,sd) for rd,sd in enumerate(seeds,1)
  for mode in ('split','external','tiny','static','noheat','free')]+[('random',r,s) for r,s in enumerate(seeds,1)]
def sample(d,seed):
 idx=np.flatnonzero((d['period']==0)&(d['step']>=49))
 _,z,n=np.unique(d['grp'][idx],return_inverse=True,return_counts=True)
 p=1./n[z];return ten(np.random.default_rng(seed).choice(idx,(600,128),p=p/p.sum()))
def modelkey(mode,sd):return mode+'_'+str(sd)
def styles(mode):return ['main','nobridge','noadapt','oldbound'] if mode=='split' else ['main']
@torch.no_grad()
def allpred(net,c,j,style):
 k=net.condition(c)
 prepared=(k,k[c.ref].mean(1))
 o=[net(c,b,style,prepared) for b in j.split(512)]
 bias,upd,w,gain,err=[torch.cat(items) for items in zip(*o)]
 h=suffix(w);spread=h.max(1).values-h.min(1).values
 if net.mode!='free':
  assert abs(w.sum(1)).max()<1.e-5 and abs((w*net.tau[:,:,0]).sum(1)).max()<1.e-5
  if style!='oldbound':assert spread.max()<.20001
 assert err.abs().max()<.0001 and torch.isfinite(bias+upd+gain).all()
 protected,fast=net.rollout(c,j,bias,w)
 return [v.cpu().numpy() for v in (bias,w,protected,fast)], [float(err.abs().max()),float(spread.max()),float(abs(w.sum(1)).max()),float(abs((w*net.tau[:,:,0]).sum(1)).max()),float(gain.mean())]
def run(d,c,mode,sd):
 name=modelkey(mode,sd);file=R/(name+'.pt');path=R/(name+'.npz')
 if path.exists():
  z=np.load(path);assert z['sig']==c.tag and file.exists()
  assert torch.load(file,map_location='cpu',weights_only=True)['sig']==c.tag
  return z['row'].tolist()
 torch.manual_seed(sd)
 m=SplitBlock(mode).cuda();optimizer=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
 t=time.time();batches=sample(d,sd)
 for n,j in enumerate(batches):
  ix=torch.cat([j,j-1])
  b,u,w,gain,err=m(c,ix)
  e=c.e[ix]-b-u
  x,y=e.chunk(2)
  loss=F.smooth_l1_loss(x,torch.zeros_like(x),beta=.6)+.4*F.smooth_l1_loss(x,y,beta=.35)+.01*b.square().mean()
  optimizer.zero_grad(set_to_none=True);loss.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
  optimizer.step()
  if n==0:print('step',name,n,float(loss.detach()),'solver',float(err.detach().abs().max()),flush=True)
 assert torch.isfinite(loss)
 m.eval();jj=targets(d);idx=ten(jj);results={}
 for style in styles(mode):
  arrays,checks=allpred(m,c,idx,style)
  for key,val in zip(('b','w','e','v'),arrays):results[style+'_'+key]=val
  if style=='main':report=checks
 temp=file.with_suffix('.partial')
 torch.save({'sig':c.tag,'weights':m.state_dict(),'mode':mode,'seed':sd},temp);temp.replace(file)
 row=[sum(p.numel() for p in m.parameters() if p.grad is not None),600,float(loss.detach()),*c.diff,*report]
 cache(name,sig=c.tag,j=jj,row=row,**results)
 print('done',name,round(time.time()-t,1),row[:3],flush=True)
 return row
def main(worker):
 lock=guard('fit'+str(worker));d=data();c=None;rows=[]
 for i,(mode,rd,sd) in enumerate(jobs()):
  if i%2!=worker:continue
  if c is None or rd!=cur:
   if c is not None:del c
   c=Context(d,rd);cur=rd;print('verified backbone',rd,c.diff,flush=True)
  rows.append([mode,rd,sd,*run(d,c,mode,sd)])
 write('train'+str(worker),rows,'method random seed parameters steps last_loss pre_error post_error native_error solve_error span sum_error trend_error gain')
 print('COMPLETE training',worker)
if __name__=='__main__':main(int(sys.argv[1]))
