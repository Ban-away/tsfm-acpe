from base16 import *
from contrast16 import measure
def calculate(z):
 u=z-z.mean(-2,keepdims=True)
 u-=component(u)
 t=np.linspace(-.5,.5,25)[:,None]
 slope=(u*t).sum(-2)/(t*t).sum()
 r=u-u.mean(-2,keepdims=True)-t*slope[...,None,:]
 return np.stack([slope,np.sqrt((r*r).mean(-2))],-2)
def flags(z):
 d=triple(z)[...,2:,:]
 return (d>1).astype('b')-(d< -1).astype('b')
def main():
 lock16=guard('time')
 cd,cm,cw,ca=common()
 vp=ids[:,None]+np.arange(-289,1)
 assert (s[vp[:,0]-299]==s[ids]).all()
 rows=[];saved=pd.read_csv(D/'pair_replay.csv')
 for k in ['none','pre']:
  a=hourly(k)
  base=np.concatenate([calculate(a[j[:,:,None]-np.arange(24,-1,-1)*12]) for j in np.array_split(vp,12)])
  with np.load(R/f'{k}.npz') as ff:
   z=np.zeros((n,3,8));z[ff['idx']]=ff['bg24']
   assert np.max(abs(z[ix,1:]-base[:,-3:]))<1e-8
  floor=np.median(z[jc,2],0)
  for amp in [2,4]:
   with np.load(R/f'path_{k}.npz') as f:v=f[f'v{amp}']
   tt=np.arange(-289,1)[:,None]+np.arange(-11,1)
   rise=amp*np.maximum(0,1+tt/288).mean(1)
   c0=flags((component(cd[vp])-cm)/cw)[...,0]
   new=flags((component(cd[vp][:,None]+rise[:,None]*vec[2:,None,:])-cm)/cw)[...,0]
   for limit in [.001,.0025,.005]:
    mu,w,alarm=measure(z[:,1]/np.hypot(z[:,2],floor),limit)
    def local(q):return flags((q[...,0,:]/np.hypot(q[...,1,:],floor)-mu)/w)
    original=(c0!=0)|(local(base)!=0).any(-1)
    assert np.array_equal(original[:,-1],(alarm|ca)[ids])
    loc=local(v)
    anyflag=(new!=0)|(loc!=0).any(-1)
    correct=(new==0)&((loc!=0).sum(-1)==1)&(np.take_along_axis(loc,(ch[2:]-1)[None,:,None,None],axis=3)[...,0]==sign[None,2:,None])
    terminal=correct[:,:,-1]&~original[:,None,-1]
    quiet=~original.any(1)[:,None]
    onset=anyflag.argmax(-1)
    first=np.take_along_axis(correct,onset[...,None],axis=-1)[...,0]
    strict=quiet&first
    def rate(m):return (avg@m).mean()
    target=saved[(saved.model==k)&(saved.method=='adjusted')&(saved.path=='new')&(saved.amplitude==amp)&(saved.limit==limit)&(saved.target=='single')].rate.item()
    assert abs(rate(terminal)-target)<1e-7
    rows.append([k,limit,amp,int(quiet.sum()),rate(quiet),rate(terminal),rate(correct.any(-1)&quiet),rate(strict),rate(strict&~terminal),rate(quiet&anyflag.any(-1)&~first),rate(strict&(onset<144)),rate(strict&(onset<216)),rate(quiet&terminal)])
  print('verified',k)
 save('timecourse',rows,'model limit amplitude quiet_trials quiet_rate terminal any_clean first_clean first_lost wrong_first first12 first18 terminal_clean')
 print('COMPLETE')
if __name__=='__main__':main()
