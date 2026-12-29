from stage34 import *
from robust32 import solve
from core33 import coords
def design(d):
 w=d['w'];x=np.zeros((len(w),160,4))
 x[:,:,0]=w[:,256:,0]-w[:,312:320,0].mean(1,keepdims=True)
 x[:,:64,3]=w[:,256:320,1]-w[:,312:320,1].mean(1,keepdims=True)
 x=x.astype('f').astype(float)
 X=np.c_[x[:,:,0].reshape(-1,20,8).mean(2),x[:,:64,3].reshape(-1,8,8).mean(2),coords(x)[1]]
 old=np.load('runs/s33_codex/design.npz')['B']
 a=d['p']<3
 err=abs(old[d['ix'][a]]-X[a]).max()
 assert err<1e-5,err
 z=history(w)[:,:,:256].reshape(-1,3,16,16).mean(-1)
 masks=np.exp(16*(np.arange(16)-15)/np.array([[128],[32]]));masks/=masks.sum(1,keepdims=True)
 F={'stats':(z@masks.T).reshape(len(w),6),'blocks':z.reshape(len(w),48),'mean':z.reshape(-1,3,2,8).mean(-1).reshape(len(w),6)}
 for k,name in enumerate(('','r')):
  f=np.load(R/f'thermal{k}.npz')
  for key in f.files:
   if key not in ('signature','prior'):F[name+key]=f[key].astype(float)
  F[name+'prior']=f['prior'].astype(float)
 model={'filter':X,'prior':np.c_[X,F['prior']],'random':np.c_[X,F['rprior']]}
 for m,U in F.items():
  if m in ['prior','rprior']:continue
  model[m]=np.c_[model['prior'],U]
  model['solo_'+m]=np.c_[X,U]
 return model
def regress(X,d,tr,te,reg=1e-4):
 return solve(X,d['y'],d['g'],d['dp'],tr,te,reg,.15,1.e6)
def test(d,pred,pairs,label):
 p=d['p'];g=d['g'];dp=d['dp'];y=d['y'];rows=[];diff=[]
 assert max(np.isnan(v).sum() for v in pred.values())==0
 cut={k:np.quantile(abs(y[p==1]-u[p==1]),.99,method='higher') for k,u in pred.items()}
 for period in [1,2,3]:
  for scope,flag in [('all',p>=0),('moving',abs(dp)>=60),('quiet',abs(dp)<60),('up',dp>=60),('down',dp<=-60)]:
   mask=(p==period)&flag;Z={};gp=g[mask];ng=len(set(gp))
   for key,f in pred.items():
    u=y[mask]-f[mask];e=by(np.c_[abs(u),u,abs(u)>cut[key]],gp)
    Z[key]=e[:,0]
    rows.append([period,scope,key,sum(mask),ng,*e.mean(0),cut[key]])
   j=np.random.default_rng(202634).integers(ng,size=(5000,ng))
   for key,base in pairs:
    v=Z[key]-Z[base]
    ci=np.quantile(v[j].mean(1),[.025,.975])
    diff.append([period,scope,key,base,ng,sum(v<0),v.mean(),*ci])
 write(label,rows,'phase subset method samples groups mae bias exceed cutoff')
 write(label+'_diff',diff,'phase subset method control groups wins delta low high')
def main():
 h=lock('read');d=dict(np.load(R/'sample.npz'));g=d['g'];p=d['p'];y=d['y']
 X=design(d);tr=p==0;ids=np.unique(g[tr]);assert len(ids)==28
 rows=[];pred={};pairs=[]
 for key,u in X.items():
  parts=[]
  for j in [14,21]:
   a=np.isin(g,ids[:j]);b=np.isin(g,ids[j:j+7])
   assert np.flatnonzero(a).max()<np.flatnonzero(b).min()
   v=regress(u,d,a,b);parts.append(by(abs(y[b]-v),g[b]).mean())
  rows.append([key,u.shape[1],*parts,np.mean(parts)])
 write('forward',rows,'method features first second mean')
 for key,u in X.items():
  pred[key]=regress(u,d,tr,p>=0)
  for ctrl in ['filter','prior','stats','whole','scaled','decay','rdecay','halves','solo_whole','solo_decay']:
   if ctrl!=key:pairs.append((key,ctrl))
 test(d,pred,pairs,'memory')
 save('models',**pred)
 print('complete',len(pred))
if __name__=='__main__':main()
