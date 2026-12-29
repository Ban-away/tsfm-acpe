"""Independent full network runs on shifted histories. Never modify the observed reference."""
from branch43 import *
@torch.inference_mode()
def main(card):
 assert torch.cuda.device_count()==1;lock=guard(f'stress{card}')
 d=data();g=d['g'];ids=[]
 for j in range(45,75):
  q=np.flatnonzero((g==j)&(d['pos']>=27))
  ids.extend(q[np.linspace(0,len(q)-1,4,dtype=int)])
 ids=np.array(ids);assert len(set(ids))==120
 x=d['x'][ids];u=d['u'][ids];coef=scales(contrasts(d['x'],d['u']),d['p']==0)
 net=net21(0);models={}
 for seed in SDS:
  models[seed]={'s42':frozen(seed)}
  for name in ['dual','post','direct','uniform','role']:
   model=Contrast(name).cuda()
   model.load_state_dict(torch.load(R/f'{name}_{seed}.pt',weights_only=True,map_location='cuda'))
   models[seed][name]=model.eval()
 G=pd.read_csv('reports/s42_codex/transfer.csv')[['T','N','P']].values.reshape(3,3,3)
 def compute(X,U):
  v=cuda(np.arcsinh(contrasts(X,U)/coef))
  z,loc,s,n=run(net,X);pred={'orig':unpack(n).cpu().numpy()[None]}
  for i,group in models.items():
   b=initial(group['s42'],z)
   a=unpack(points(net,end42(net,b),loc,s))
   pred.setdefault('s42',[]).append(a.cpu().numpy())
   for name,m in group.items():
    if name=='s42':continue
    w=m(net,z,b,loc,s,v);pred.setdefault(name,[]).append(w.cpu().numpy())
  y={k:np.asarray(q,dtype='float64') for k,q in pred.items()}
  y['dual_gain']=y['dual']+np.einsum('hij,nj->nhi',G-np.eye(3),X[:,-3:].mean(1))
  return y
 base=compute(x,u);errs=[]
 for k,a in base.items():
  if k=='dual_gain':continue
  for j,r in enumerate(a):
   q=cached(None if k=='orig' else SDS[j])[ids] if k in ['orig','s42'] else np.load(R/f'{k}_{SDS[j]}.npz')['y'][ids]
   err=abs(r-q).max();assert err<1.e-4
   errs.append([k,0 if len(a)==1 else SDS[j],err])
 table(f'replay{card}',errs,'method seed maximum')
 rows=[]
 for shape in (['steady','late'] if not card else ['ramp','pulse']):
  a=np.ones(48)
  if shape=='late':a[:-6]=0
  if shape=='ramp':a[:12]=0;a[12:]=np.arange(1,37)/36
  if shape=='pulse':a[:36]=0;a[-6:]=0
  for j,amp in enumerate([2.,20.,2.]):
   delta=np.eye(3)[j]*amp;out={k:[] for k in base}
   for sign in [-1,1]:
    alt=compute(x+sign*a[None,:,None]*delta,u)
    for k,r in alt.items():
     out[k].append((r-base[k])/sign)
   for k,b in out.items():
    z=np.concatenate(b,0)
    if shape=='steady':
     target=(G@delta if k=='dual_gain' else delta)
     assert abs(z-target).max()<1e-3,(k,abs(z-target).max())
    for i,h in enumerate([1,3,6]):
     value=z[:,:,i,j].ravel()/amp
     rows.append([shape,'TNP'[j],k,h,len(x),value.mean(),*np.quantile(value,[.05,.95]),abs(value-1).mean(),abs(value).mean(),abs(value-1).max(),*abs(z[:,:,i,:]).mean((0,1))])
 table(f'stress{card}',rows,'profile source method hour contexts gain q05 q95 held_error reset_error max_deviation abs_T abs_N abs_P')
 print('done',card)
if __name__=='__main__':main(int(sys.argv[1]))
