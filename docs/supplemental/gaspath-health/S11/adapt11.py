from eval11 import *
from review10 import crit,ci
perf=[];screen=[];pairs=[]
def basis(x,ss):
 # Separate a near-onset offset, an attenuating transient and a slower relaxation.
 phi=np.stack([np.ones(len(ss)),np.exp(-ss/8),np.exp(-ss/32)],1)
 return (x[:,None,:,None]*phi[None,:,None,:]).reshape(len(x),len(ss),-1)
def fit(h):
 ids,ss,g,masks,Y,P,H=align(h);tr,ca,te=masks
 y=Y[:,:,2];w=history(raw[ids,192:256])[:,:,2]
 last=w[:,-8:].mean(1)
 # 4 statistics from observed history, same width as the four forecast coordinates.
 local=np.stack([w[:,-1]-last,w[:,-4:].mean(1)-last,last-w[:,-16:-8].mean(1),last-w[:,-32:-16].mean(1)],1)
 features={'local':local,'history64':w-last[:,None]}
 for seed in range(4):
  f=np.load(old/f'native{seed}.npz')
  mapping={v:k for k,v in enumerate(f['ids'])}
  ix=[mapping[v] for v in ids]
  for mode in ['group','uni']:
   features[mode+str(seed)]=f[mode][ix][:,[2,4,8,16],2].astype(float)
 a=np.load(R/f'step{h}.npz');assert np.array_equal(a['ids'],ids)
 ref=a['strong_constant']
 cand={'strong':ref,'S10_added':a['S10_added'],'fixed_decay':a['strong_decay_cal'],'hold_forecast':a['strong_group0_cal']}
 for key,z in features.items():
  F=scaled(basis(z,ss),tr)
  cand[key]=reg(F,y,g,masks,ref,True)
  if key.startswith(('uni','group')):
   A=scaled(basis(local,ss),tr)
   cand['local_'+key]=reg(np.concatenate([A,F],2)/np.sqrt(2),y,g,masks,ref,True)
 # Freeze the short extrapolation and refit the forced part with identical controls.
 p=scaled(P,tr)
 f=np.concatenate([p,np.ones_like(p[:,:,:1]),scaled(thermal(ids,ss),tr)],2)
 hist=scaled(H,tr)
 for tau in [8,16,32]:
  shape=1-np.exp(-(ss+4.5)/tau)
  prior={'last4':local[:,1:2]*shape/(1-np.exp(-2/tau))}
  for key in ['group0','uni0']:
   prior[key]=features[key][:,2:3]*shape/(1-np.exp(-12.5/tau))
  for key,offset in prior.items():
   base=reg(f,y,g,masks,offset)
   cand['sat'+str(tau)+'_'+key]=reg(hist,y,g,masks,base,True)
 atomic(R/f'adapt{h}.npz',ids=ids,ss=ss,**cand)
 cmd=tb.step.values[ids]
 curve=meanby((raw[ids[tr],256:257+h,9]-raw[ids[tr],248:256,9].mean(1,keepdims=True))*200/cmd[tr,None],g[tr]).mean(0)
 slope=-np.gradient(np.convolve(np.pad(curve,(2,2),mode='edge'),np.ones(5)/5,'valid'))[ss]
 response=raw[ids,256:257+h,9]
 tests={'lag'+str(r):response[:,np.maximum(0,ss-r)]-response[:,ss] for r in [4,8,12]}
 tests.update(gain80=-.2*y,gain120=.2*y,rise1=np.clip(ss/32,0,1)[None,:],drop1=-np.clip(ss/32,0,1)[None,:])
 sep=thin(tb.time.values[ids],h)
 stats={}
 for key,z in cand.items():
  residual=y-z
  for label,m in [('cal',ca),('late',te),('separated',te&sep),('up',te&(cmd>0)),('down',te&(cmd<0))]:
   e=meanby(abs(residual[m]).mean(1),g[m])
   perf.append([h,key,label,m.sum(),len(e),e.mean(),int(np.array_equal(z,ref))])
   if label=='late':stats[key,'mae']=e
  scale=meanby(abs(residual[ca]),g[ca]).mean(0).clip(.05)
  v=curve[ss]/scale;d=slope/scale
  d=d-v*(v@d)/(v@v)
  def score(e):return np.sign(cmd)*((e/scale)@d)/np.linalg.norm(d)
  def agg(q):return meanby(q[te].astype(float),g[te])
  base=score(residual);th=crit(base[ca],g[ca]);bg=base>th
  stats[key,'background']=agg(bg)
  for tag,change in tests.items():
   y1=score(residual+change);al=y1>th
   rate=agg(al&~bg)
   stats[key,tag]=rate
   delta=y1[te,None]-base[te][None,:];wt=weights(g[te])
   auc=wt@((delta>0)+.5*(delta==0))@wt
   screen.append([h,key,tag,th,agg(bg).mean(),rate.mean(),auc])
 for refkey in ['strong','local','uni0','history64','local_group0','sat16_last4']:
  for (key,metric),val in stats.items():
   if key==refkey:continue
   dif=val-stats[refkey,metric]
   pairs.append([h,key,refkey,metric,len(val),sum(dif<0),dif.mean(),*ci(dif)])
if __name__=='__main__':
 for h in [32,96]:fit(h)
 for fn,records,cols in [('adapt',perf,'seconds method subset events runs mae same_as_base'),('monitor',screen,'seconds method scenario threshold background added auc'),('contrast',pairs,'seconds method reference metric runs smaller delta low high')]:
  z=pd.DataFrame(records,columns=cols.split())
  z.to_csv(D/(fn+'.csv'),index=False,float_format='%.9f')
  if fn=='adapt':print(z[z.subset=='late'].pivot(index='method',columns='seconds',values='mae').round(5))
  if fn=='monitor':print(z[(z.scenario=='lag8')&(z.seconds==96)].round(4).to_string(index=False))
