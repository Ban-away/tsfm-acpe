"""Cross-check detection and original-background burden under each locked threshold."""
from evaluate28 import *
def main():
 w,g,f,t=load();Y=block(center(signals(w)[1]));c=f==1;b=f==2
 old=np.load('runs/s24_codex/actual96.npz')
 preds={'native':native(t),'old_combined':old['power'][:,[1,5],2:]}
 for k in ['commonNP','commonP','coupled','residual','lag9','actuator']:
  preds[k]=np.load(R/(k+'.npz'))['pred']
 tbl=pd.read_csv(D/'alarms.csv').set_index(['method','task'])
 obs={};rows=[]
 for nm,v in preds.items():
  e=Y-v
  for task in ('common','single'):
   cutoff=tbl.loc[nm,task].threshold
   def score(r):
    if task=='common':return r[:,:,0:1]
    d=r[:,:,1:]
    return np.stack([d[:,:,k]/np.hypot(.08,np.delete(d,k,axis=-1).std(-1)) for k in range(8)],-1)
   clean=abs(score(e[b])).max((1,2))<=cutoff
   ramp=(np.arange(96)+.5)/48
   u=np.array([ramp[16:32].mean(),ramp[-16:].mean()])
   temp=e[b,:,1:]+e[b,:,:1];hits=[]
   for k in (range(8) if task=='single' else [0]):
    for s in (-1,1):
     d=temp.copy()
     if task=='common':d+=s*u[None,:,None]
     else:d[:,:,k]+=s*u
     d0=d.mean(2,keepdims=True)
     q=score(np.concatenate([d0,d-d0],-1))
     flags=np.stack([q.max(1)>cutoff,q.min(1)<-cutoff],1)
     hits.append(clean & flags[:,int(s<0),k] & (flags.sum((1,2))==1))
   z=by(np.column_stack([~clean,np.mean(hits,0)]),g[b]);obs[nm,task]=z
   assert abs(z.mean(0)-tbl.loc[nm,task][['background','exact']].values).max()<2e-6
 for nm,ref in [('commonNP','coupled'),('commonNP','commonP'),('commonP','old_combined'),('commonNP','residual'),('lag9','coupled'),('commonNP','old_combined')]:
  for task in ('common','single'):
   z=obs[nm,task]-obs[ref,task];rows.append([nm,ref,task,len(z),z[:,0].mean(),*ci(z[:,0]),z[:,1].mean(),*ci(z[:,1])])
 save('paired',rows,'method base task groups bg_delta bg_low bg_high hit_delta low high')
 print('COMPLETE independent score check')
if __name__=='__main__':main()
