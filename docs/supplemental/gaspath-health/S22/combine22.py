from fit22 import *
def fork(y,b,p):
 v=y.copy();v[:,:,:2]=b[:,:,:2];v[:,:,3:]=p[:,:,3:];return v
def main():
 lockfile=lock('combine');scores=[];pairs=[];params=[];assoc=[]
 for h in (32,96):
  ids,w,z,y,g,f=get(h)
  a=dict(np.load(R/('pred%d.npz'%h)));assert np.array_equal(a.pop('ids'),ids)
  X=features(w,z)
  for k in ['soft0','swap0']+[s+str(i) for s in ['free','soft'] for i in [1,2,3]]:
   q=np.load(R/(k+'.npz'));ix=np.searchsorted(q['ids'],ids)
   assert np.array_equal(q['ids'][ix],ids)
   a[k]=q['values'][ix,:h//16].astype(float);assert np.isfinite(a[k]).all()
   a['joint_'+k],c=stats(X,y,g,f,a[k]);params.append([h,k,*c])
  for k in ['soft0','swap0','power0','full0','role0','split0','reverse0']+[s+str(i) for s in ['free','soft'] for i in [1,2,3]]:
   a['multi_'+k]=fork(a['joint_'+k],a['physics'],a[k])
  for k in ['soft','free']:
   a['multi_'+k+'R']=np.mean([a['multi_'+k+str(i)] for i in [1,2,3]],0)
  a['localhold']=fork(a['physics'],a['physics'],a['hold'])
  # Additional physical reference using a bank of lagged power features and nonlinear interactions
  p=w[:,:,1]
  U=[]
  for t in (1,2,8,32,64):
   b=smooth(p,t)
   r=(b[:,64:]-b[:,56:64].mean(1,keepdims=True)).reshape(len(w),-1,16).mean(2)
   U.extend([r,r*abs(r)])
  features2=[np.concatenate([x,np.stack(U,2)],2) for x in X]
  a['lagbank'],c=stats(features2,y,g,f);params.append([h,'lagbank',*c])
  atomic(R/('all%d.npz'%h),ids=ids,**a)
  corrs=[]
  for part in range(3):
   u=y[f==part,:,3:].reshape(-1,8)
   corrs.append(np.corrcoef(u.T)[np.triu_indices(8,1)])
  for i,j in [(0,1),(0,2),(1,2)]:
   u,v=corrs[i],corrs[j]
   assoc.append([h,i,j,np.corrcoef(u,v)[0,1],sum(u*v<0),sum((u*v<0)&(abs(u)>.2)&(abs(v)>.2))])
  for tag,flag in [('cal',f==1),('late',f==2),('up',(f==2)&(tb.step.values[ids]>0)),('down',(f==2)&(tb.step.values[ids]<0))]:
   vals={}
   for k,v in a.items():
    loss=meanby(losses(y[flag],v[flag]),g[flag]);vals[k]=loss
    scores.append([h,tag,k,sum(flag),len(loss),*loss.mean(0)])
   for k in ['multi_full0','multi_soft0','soft0','joint_soft0']:
    for b in ['physics','lagbank','localhold','full0','role0','swap0','joint_full0','joint_swap0','multi_swap0','multi_full0','multi_soft0','multi_split0','multi_power0','multi_freeR','multi_softR']:
     if k!=b and (k.startswith('multi') or k.replace('soft','')==b.replace('swap','') or b in ('physics','joint_full0','full0')):
      for i,m in enumerate(groups):pairs.append([h,tag,k,b,m,*ci(vals[k][:,i],vals[b][:,i])])
 write('combined',scores,'seconds part model events segments shaft pressure mean local probe')
 write('compare',pairs,'seconds part model baseline target segments better estimate reference delta low high')
 write('ridge_more',params,'seconds feature shaft pressure mean local')
 write('association',assoc,'seconds period1 period2 correlation sign_change strong_reversal')
if __name__=='__main__':main()
