"""Additional evaluation and falsification checks."""
from transfer27 import records,cases
from eval27 import *
def both(key):
 u=[np.load(R/f'robust_{key}_{card}.npz') for card in (0,1)]
 assert u[0]['sig']==u[1]['sig']
 def read(tag):
  arr=[z[tag] for z in u]
  v=np.empty((*arr[0].shape[:-3],sum(x.shape[-3] for x in arr),2,8),arr[0].dtype)
  for r in (0,1):
   if key=='study' and tag!='clean':
    ids=np.flatnonzero(evaluation()[3])%2
    v[...,ids==r,:,:]=arr[r]
   else:v[...,r::2,:,:]=arr[r]
  return v
 return read
def main():
 guard=lock('verify')
 meta,e=source();j,idx,c,b,q=evaluation()
 g=meta['g'][idx];move=meta['power'][idx]>=60
 a,x,valid,extra,gap=records();w=a['w'][valid]
 u=(x['y']-x['power'])[valid][:,[1,5],3:];V=a['g'][valid]
 amp=abs(w[:,-8:,1].mean(1)-w[:,56:64,1].mean(1))
 study=both('study');grid=both('grid')
 v=study('clean');test=grid('clean')
 z=e[idx]
 rows=[]
 for mid,method in enumerate(['clipped_peer','clipped_inside']):
  clean0=local_scores(z/v[mid]);cut=quantile(clean0[c],g[c])
  for key,ds,src,grp,masks,sel,zero in [
    ('study',study,z[b],g[b],{'late':np.ones(sum(b),bool),'late_move':move[b],'replay_move':np.isin(np.flatnonzero(b),q)&move[b]},b,clean0[b]),
    ('grid',grid,u,V,{'all':amp>=0,'higher':amp>=150,'lower':amp<150},np.ones(len(u),bool),local_scores(u/test[mid]))]:
   for tag,values,K in cases(len(sel)):
    if tag not in ('full','pair','opposed') or (key=='study' and tag!='full'):continue
    scores=(src[None]+values[None,sel,:,None]*(K-K.mean(1,keepdims=True))[:,None,None,:])/ds(tag)[mid]
    calls=np.stack([scores.max(2)>cut,scores.min(2)<-cut],axis=2)
    labels=np.stack([K>0,K<0],axis=1)
    exact=(calls==labels[:,None]).all((2,3))
    ok0=zero<=cut;hit=(ok0[None]&exact).mean(0)
    for name,p in masks.items():
     vec=by(hit[p],grp[p])
     rows.append([method,key,name,tag,len(vec),p.sum(),cut,by(clean0[c]>cut,g[c]).mean(),by(~ok0[p],grp[p]).mean(),vec.mean(),*interval(vec)])
 write('clipped',rows,'method sample cohort change groups points cut cal_rate background exact low high')
 checks=[]
 def ensure(n,value,limit):
  assert value<=limit,(n,value,limit)
  checks.append([n,value,limit])
 ensure('mixed_periods',sum(len(set(meta['g'][meta['f']==k])) for k in (0,1,2))-len(set(meta['g'])),0)
 ensure('overlap',sum(gap<160),0)
 ensure('weights',abs(12-len(list(R.glob('*.pt')))),0)
 ensure('baseline_contamination',abs(e.sum(-1)).max(),.0001)
 # Verify on direct sensor values and re-run all data transformations of the original forecast inputs.
 from net22 import make
 from base22 import channels
 W=np.load(O/'aligned.npz')['w'][::131].copy()
 def target(w):
  y=channels(w);return y[:,64:].reshape(len(w),6,16,11).mean(2)[:,[1,5],3:]-y[:,56:64,3:].mean(1,keepdims=True)
 h=make(W,True);Y=target(W);dr=np.clip((np.arange(96)+.5)/96,0,1)
 patch=next(scenarios())[1];maxerr=np.zeros(4)
 for i in range(8):
  for mode in ('all','one','start'):
   w=W.copy()
   if mode=='all':w[:,64:,-8:]+=2*dr[:,None]
   elif mode=='start':w[:,:,i-8]+=2.
   else:w[:,64:,i-8]+=2*dr
   H=make(w,True);assert np.array_equal(np.isnan(h),np.isnan(H))
   ix={'one':1,'all':2,'start':3}[mode]
   maxerr[0]=max(maxerr[0],np.nanmax(abs(H-h)))
   maxerr[ix]=max(maxerr[ix],abs(target(w)-Y-(patch[:,None]*(np.eye(8)[i]-.125) if mode=='one' else 0)).max())
 for name,num in zip(['forecast_features','single_shift','common_cancelled','preexisting_cancelled'],maxerr):ensure(name,num,1e-8)
 ensure('target_scale',pd.read_csv(D/'invariance.csv').max_difference.max(),.0002)
 ensure('clipped_scale',max(float(np.load(p)['self_error']) for p in R.glob('robust_*.npz')),.0002)
 ensure('calibration_limit',pd.read_csv(D/'background.csv').query("stratum=='cal' and rule in ['single','joint','persistent']").balanced.max(),.01000001)
 ensure('late_periods',len(set(g[b])&set(g[c])),0)
 write('checks',checks,'item observed maximum')
 print('COMPLETE verification')
if __name__=='__main__':main()
