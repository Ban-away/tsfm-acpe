from common31 import *
from scipy.linalg import solve
def ci(x):
 n=len(x);r=np.random.default_rng(202631).integers(n,size=(5000,(n+2)//3))
 v=(r[:,:,None]+np.arange(3))%n
 return np.quantile(x[v.reshape(5000,-1)[:,:n]].mean(1),[.025,.975])
def weight(g):
 _,a,n=np.unique(g,return_inverse=True,return_counts=True)
 return 1/n[a]/len(n)
def physical(d):
 a=d['X'];blocks=[]
 for k in (1,4,12):
  u=a.copy()
  for i in range(1,48):u[:,i]=u[:,i-1]+(1-np.exp(-1/k))*(a[:,i]-u[:,i-1])
  blocks.extend([(a-u).mean(1),np.abs(a-u).mean(1)])
 m=a.mean(1);x,y=np.triu_indices(3)
 return m,np.column_stack([m,(a[:,:,x]*a[:,:,y]).mean(1),a.std(1),*blocks])
def fit(d,blocks):
 i,j,_,_=pairs(d);ok=d['period'][j]==0;i=i[ok];j=j[ok]
 w=weight(d['group'][j]);y=d['y'][j]-d['y'][i]
 assert (d['period'][i]==0).all() and (d['i'][j]-d['i'][i]>=48).all()
 def norm(a):
  v=a.astype(float);r=np.sqrt(w@np.sum((v[j]-v[i])**2,1))
  assert r>1.e-10
  return (v-v[i].mean(0))/r
 x=np.column_stack([norm(a) for a in blocks])/np.sqrt(len(blocks))
 A=(x[j]-x[i])*np.sqrt(w)[:,None];b=y*np.sqrt(w)
 if A.shape[1]>len(A):coef=A.T@solve(A@A.T+.01*np.eye(len(A)),b,assume_a='pos')
 else:coef=solve(A.T@A+.01*np.eye(A.shape[1]),A.T@b,assume_a='pos')
 return x@coef
def main():
 hold=lock('fit');d=load();m,h=physical(d);g=d['group']
 values={'previous':np.zeros(len(m)),'linear':fit(d,[m]),'physical':fit(d,[h])}
 for k in ('plain','tangent','value','last','instance','rand1','rand2','rand3'):
  a=np.load(R/(k+'.npz'))['features']
  parts=np.split(a,2,axis=1)
  values[k]=fit(d,parts)
  if k in ('plain','tangent'):values['mix_'+k]=fit(d,[h,h,*parts])
  if k=='tangent':
   for col,name in enumerate(('midread','lastread')):values[name]=fit(d,[parts[col]])
 values['random']=np.mean([values['rand'+str(i)] for i in range(1,4)],0)
 save('corrections',**values)
 stats=[];contrast=[];check=[];metrics={}
 _,_,u,v=pairs(d)
 for label,i,j in [('boundary',d['end'][:-1],d['start'][1:]),('within',u,v)]:
  period=d['period'][j]
  for key,b in values.items():
   r=d['y']-b;err=r[j]-r[i]
   assert np.isfinite(err).all()
   cut=np.max(abs(err[period==1]))
   for f in (0,1,2):
    ix=period==f;z=err[ix];gg=g[j[ix]]
    loss=by(abs(z),gg)
    metrics[label,f,key]=loss
    stats.append([label,f,key,len(z),len(loss),loss.mean(),np.median(abs(z)),abs(z).mean(),np.mean(abs(z)>2),np.mean(abs(z)>cut),cut,np.mean(z),np.quantile(abs(z),.9)])
   # Exact affine transport and losses with a split timestamp.
   a=d['start'][:-1];p=d['end'][:-1];q=d['start'][1:]
   cyc=(b[p]-b[a])+(b[q]-b[p])-(b[q]-b[a])
   if label=='boundary':check.append([key,np.max(abs(cyc)),np.max(abs((r[q]+2)-(r[p]+2)-(r[q]-r[p]))),np.max(abs((r[q]+2)-r[p]-(r[q]-r[p])-2))])
  for key in ('tangent','mix_tangent','plain','physical'):
   for ctrl in ('previous','linear','physical','plain','value','last','instance','random','mix_plain'):
    if key==ctrl:continue
    delta=metrics[label,2,key]-metrics[label,2,ctrl]
    contrast.append([label,key,ctrl,len(delta),sum(delta<0),delta.mean(),*ci(delta)])
 write('errors',stats,'kind fold method pairs runs mae median_abs pooled_mae above2 background cutoff bias p90')
 write('paired',contrast,'kind method control runs better delta low high')
 write('transport_check',check,'method closure both_shift current_shift')
 print('PASS',len(values))
if __name__=='__main__':main()
