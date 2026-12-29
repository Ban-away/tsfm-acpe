from common36 import *
from robust32 import solve
from alarm36 import groups,evaluate
def main():
 guard=lock('compare')
 d=data();p=d['p'];g=d['g']
 tr=p==0;te=p>=0
 arr=dict(np.load(R/'physical.npz'))
 m=np.load(R/'regressors.npz')['state']
 out={k:arr[k][:,2] for k in ['state','fixed']}
 for i in [0,1]:
  f=np.load(R/f'net{i}.npz');u=np.load(R/f'message{i}.npz');b=np.load(R/f'read{i}.npz')
  prefix='random_' if i else ''
  ref=f['hold'][:,2].astype(float)
  for k in b.files:out[k]=b[k][:,2]
  for name in ['native','k16','external','m16','m32']:
   if name=='m32' and i:continue
   if name=='external':
    from decode36 import kernel
    v=(f['native'][:,2].astype(float)-ref)@kernel(16).T
   else:v=(u if name.startswith('m') else f)[name][:,2].astype(float)-ref
   for tag,pen,X,all6 in [('',.0053,m,False),('_weak',.00053,m,False),('_strong',.053,m,False),('6',.0053,m,True),('_base',.0053,m[:,:53],False)]:
    k=prefix+name+tag
    if k in out:continue
    z=np.c_[X,ref,v] if all6 else np.c_[X,ref[:,-1],v[:,-1]]
    out[k]=solve(z,d['y'][:,2],g,d['dp'],tr,te,pen/z.shape[1],.15,1e6)
 assert all(np.isfinite(u).all() for u in out.values())
 save('message_predictions',**out)
 rows=[];pairs=[];diag=[]
 for phase,sub,j in groups(d):
  values={};n=len(np.unique(g[j]))
  indices=np.random.default_rng(202636).integers(n,size=(5000,n))
  for k,y in out.items():
   err=abs(d['y'][j,2]-y[j]);v=by(err,g[j]);values[k]=v
   rows.append([phase,sub,k,len(err),n,v.mean(),err.mean()])
  def contrast(name,control,q):
   pairs.append([phase,sub,name,control,n,(q<0).sum(),q.mean(),*np.quantile(q[indices].mean(1),[.025,.975])])
  for tag in ['','_base','6','_weak','_strong']:
   for prefix in ['','random_']:
    k=prefix+'m16'+tag
    for c in ['native','external','k16']:
     z=prefix+c+tag
     contrast(k,z,values[k]-values[z])
   for c in ['random_m16'+tag,'m32'+tag,'fixed' if tag=='_base' else 'state']:
    contrast('m16'+tag,c,values['m16'+tag]-values[c])
   contrast('interaction'+tag,'zero',values['m16'+tag]-values['native'+tag]-values['random_m16'+tag]+values['random_native'+tag])
  f=np.load(R/'net0.npz');a=np.load(R/'message0.npz')
  b=f['native'][j,2,-1]
  diag.append([phase,sub,len(b),*np.median(abs(np.c_[d['y'][j,2],b-f['hold'][j,2,-1],f['k16'][j,2,-1]-b,a['m16'][j,2,-1]-b]),axis=0)])
 write('message_mae',rows,'phase subset method windows groups segment_mae pooled_mae')
 write('message_pair',pairs,'phase subset method control groups wins delta low high')
 write('transmission',diag,'phase subset n actual load_difference kernel_shift message_shift')
 pred={}
 for key in ['m16','m32','random_m16','m16_base','native_base','external_base']:
  z=arr['fixed' if key.endswith('base') else 'state'].copy()
  z[:,2]=out[key];pred[key]=z
 evaluate(pred,'message')
 print('ok')
if __name__=='__main__':main()
