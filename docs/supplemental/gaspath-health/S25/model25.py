"""Paired component checks and physical observability of the short signal path."""
from timing25 import *
from fit22 import ci,unpack,features
from net22 import make
def main():
 lock=open(R/'models.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 comp=[];profile=[];obs=[]
 for name in ['main32','main96','stream96','actual96']:
  a=np.load(Path('runs/s24_codex')/(name+'.npz'))
  b=a['f']==2;g=a['g'][b];y=a['y'][b]
  assert np.max(abs(y[:,:,3:].sum(2)))<1e-5
  losses={}
  for k in ['zero','physics','power','triple']+(['forward','reverse'] if name.startswith('main') else []):
   p=a[k][b]
   assert np.array_equal(a['physics'][b,:,:2],p[:,:,:2])
   v=abs(p-y)[:,:,3:];u=abs(unpack(p)-unpack(y))[:,:,3:]
   score={'mean':abs(y[:,:,2]-p[:,:,2]).mean(1),'local':v.mean((1,2)),'total':u.mean((1,2))}
   for i in range(8):
    score['omit'+str(i+1)]=np.delete(v,i,axis=2).mean((1,2))
    profile.append([name,k,i+1,by(v[:,:,i].mean(1),g).mean(),by(u[:,:,i].mean(1),g).mean()])
   losses[k]={metric:by(vec,g) for metric,vec in score.items()}
  for cur,ref in [('triple','power'),('power','zero'),('triple','physics'),('forward','triple'),('reverse','triple')]:
   if cur not in losses:continue
   for key,val in losses[cur].items():
    if key.startswith('omit') and cur!='triple':continue
    comp.append([name,cur,ref,key,*ci(val,losses[ref][key])])
  if name!='main96':continue
  x,w,sg,f=data()
  assert np.array_equal(sg[b],g)
  ww=w[b];r0=make(ww,True)
  from base22 import channels
  def centered(z):
   u=channels(z);u-=u[:,56:64].mean(1,keepdims=True)
   return u
  old=features(ww,centered(ww))
  for span in ('all','after'):
   for case in range(9):
    tmp=ww.copy()
    delta=np.zeros(8);delta[:]=2 if not case else 0
    if case:delta[case-1]=2
    tmp[:,0 if span=='all' else 64:,-8:]+=delta
    v=make(tmp,True)
    assert np.array_equal(np.isnan(v),np.isnan(r0))
    xdiff=np.nanmax(abs(v-r0))
    new=features(tmp,centered(tmp))
    fdiff=max(abs(u-v).max() for u,v in zip(old,new))
    def target(z):
     u=centered(z)
     return unpack(u[:,64:].reshape(len(z),6,16,11).mean(2))[:,:,3:]
    dy=target(tmp)-target(ww)
    err=abs(dy-(delta if span=='after' else np.zeros(8))).max()
    obs.append([span,case,len(g),xdiff,fdiff,abs(dy).max(),err])
    assert err<1e-8 and xdiff<1e-8 and fdiff<1e-8
 write('model_gain',comp,'cohort current reference metric groups improved mae baseline difference low high')
 write('probe_gain',profile,'cohort model probe local total')
 write('observable',obs,'span probe events maximum_input_change maximum_readout_feature_change maximum_target_change identity_error')
 print('complete')
if __name__=='__main__':main()
