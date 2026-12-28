"""Falsification in raw coordinates and previously selected real event. Never infer a fault label."""
from hidden29 import extract
from data23 import full
from fit29 import *
def event():
 z=np.load('runs/s18_codex/focused_seconds.npz');cols=z['cols'].tolist()
 v=z['v'][:,[cols.index(i) for i in [6,155,86,487,262,60,90,94,66,263,220,221,222,223,224,227,228,229]]]
 offsets=np.array([-160,-32,-16,0,16,32,160])
 w=full(np.column_stack([np.arange(len(v)),v])[600+offsets[:,None]+np.arange(-64,96)])
 w[:,:,0]=0
 assert np.isfinite(w).all()
 return w,offsets
def perturb(w,ds,dt,scale,fullspan=False):
 z=w.copy()
 a=np.ones(160) if fullspan else np.r_[np.zeros(64),(np.arange(96)+.5)/96]
 z[:,:,4]+=ds*scale[0]*a*np.sqrt((z[:,:,6]+273.15)/288.15)
 z[:,:,5]+=ds*scale[1]*a/1000
 z[:,:,9:]+=dt*a[None,:,None]
 return z
def main(card):
 name=['commonP','commonNP'][card];guard0=guard('stress'+str(card))
 dst=R/f'stress{card}.npz'
 sig=signature(__file__,D/'stress.md',D/'fit29.py',*[R/f'query{card}_{k}.pt' for k in seeds])
 if dst.exists():
  assert np.load(dst)['sig']==sig;print('cached stress',card);return
 w,g,f,t=load();tr=f==0;late=np.flatnonzero(f==2)
 ix=np.union1d(late[::7],late[np.unique(g[late],return_index=True)[1]])
 x,y=signals(w[tr]);nc=[1,3][card];B=solve(bank(x[:,:,:nc]),y,g[tr]);B[:,1:]=0
 scale=np.diff(np.quantile(center(x)[:,-16:,1:].mean(1),[.25,.75],axis=0),axis=0)[0]
 net=model();tower=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
 tower.requires_grad_(False).eval()
 sig0=signature_fit(card);heads=[]
 for seed in seeds:
  m=Thermal('query',16,nc*5).cuda()
  z=torch.load(R/f'query{card}_{seed}.pt',map_location='cpu',weights_only=True)
  assert z['signature']==sig0;m.load_state_dict(z['weights']);heads.append(m.eval())
 base=np.load(R/f'base{card}.npz')
 from score29 import fitcut
 sel=f==1
 V=[];S=[]
 for seed in seeds:
  a=np.load(R/f'query{card}_{seed}.npz');V.append(a['mu'].astype(float));S.append(a['scale'].astype(float))
 mu=np.mean(V,0)[:len(f)];s=np.mean(S,0)[:len(f)]
 k=fitcut(base['y'][:len(f)]-mu,s,g,sel)[1]
 fixed=fitcut(base['y'][:len(f)]-base['ref'][:len(f)],np.ones_like(s),g,sel)[1]
 E=base['y'][:len(f)]-base['ref'][:len(f)]
 k0=fitcut(E,base['scale'][:len(f)],g,sel)[1]
 X0,K0,_=construct(w[tr],nc,B)
 @torch.inference_mode()
 def forward(u):
  a,b,l=construct(u,nc,B);r=[]
  for j,d in enumerate((32,96)):
   chunks=[]
   for start in range(0,len(u),48):
    stop=start+48;v,h,_=extract(net,u[start:stop,:64+d],name,B)
    args=[ten(h),ten(a[start:stop,j]),ten(b[start:stop,j]),ten(l[start:stop,j]),ten(v[:,0]),tower]
    p,q,_=zip(*(m(*args) for m in heads))
    chunks.append(np.stack([v[:,0],np.full(len(v),fixed),torch.stack(p).mean(0).cpu().numpy(),k*torch.stack(q).mean(0).cpu().numpy()],1))
   r.append(np.concatenate(chunks))
  xx=np.concatenate([X0,a]);kk=np.concatenate([K0,b])
  ee=np.concatenate([E[tr],np.zeros((len(a),2))]);gg=np.r_[g[tr],np.zeros(len(a))]
  ss=plain_scale(xx,kk,ee,gg,np.arange(len(gg))<sum(tr))[-len(a):]
  val=np.stack(r,axis=1)
  return np.concatenate([val,val[:,:,:1],(k0*ss)[:,:,None]],-1)
 ev,off=event()
 e=forward(ev)
 obs=block(center(ev[:,:,9:10]))[:,:,0]
 jj=np.arange(0,len(ix),13)
 ref=forward(w[ix][jj])
 rows=[]
 for kind in ('ramp','existing'):
  z=perturb(w[ix][jj],0,2.,scale,kind=='existing')
  pred=forward(z);target=block(center(z[:,:,9:10]))[:,:,0]
  a=abs(pred-ref).max();err=abs(target-base['y'][ix][jj]-(0 if kind=='existing' else np.array([.5,2*88/96]))).max()
  assert a<1.e-4 and err<1.e-8,(a,err)
  rows.append([kind,len(jj),a,err])
 saved=np.stack([base['ref'][ix],np.full((len(ix),2),fixed),mu[ix],s[ix]*k,base['ref'][ix],base['scale'][ix]*k0],2)
 err=abs(ref-saved[jj]).max();assert err<.001,err
 rows.append(['rebuild',len(jj),err,0.])
 result=[]
 for sign in (-1,1):
  a=perturb(w[ix],sign,2.,scale);v=forward(a);result.append(v)
  b0=block(center(a[:,:,9:10]))[:,:,0]
  assert np.max(abs(b0-base['y'][ix]-np.array([.5,2*88/96])))<1e-8
  if card==0:assert abs(v-saved).max()<.001
 print('verified',card,rows)
 write('raw'+str(card),rows,'scenario windows prediction_check target_check')
 atomic(dst,sig=sig,ix=ix,scale=scale,event=e,obs=obs,offset=off,base=saved,mod=np.stack(result),y=base['y'][ix])
 print('COMPLETE stress',card)
if __name__=='__main__':main(int(sys.argv[1]))
