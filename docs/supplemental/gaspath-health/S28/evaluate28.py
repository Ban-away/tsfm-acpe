from model28 import *
def by(v,g):
 return np.stack([v[g==i].mean(0) for i in np.unique(g)])
def ci(v):
 rng=np.random.default_rng(202628);return np.quantile(v[rng.integers(len(v),size=(5000,len(v)))].mean(1),[.025,.975])
def save(name,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert df.notna().all().all()
 path=D/(name+'.csv');tmp=path.with_suffix('.tmp')
 df.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(path)
def block(y):
 return np.stack([y[:,80:96].mean(1),y[:,144:160].mean(1)],axis=1)
def quantile(v,g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 s=np.argsort(v);return v[s[np.searchsorted(np.cumsum(1/n[i[s]]),len(n)*.99-1e-10)]]
def local(e):
 z=e-e.mean(-1,keepdims=True)
 u=(np.sum(z**2,-1,keepdims=True)-8*z**2/7).clip(0)/7
 return e/np.sqrt(.08**2+u)
def monitor(e,g,f):
 c=f==1;b=f==2
 common=e[:,:,0];lc=e[:,:,1:];rows=[]
 amp=np.array([.5,2*88/96])
 for kind in ['common','single']:
  scores=abs(common).max(1) if kind=='common' else abs(local(lc)).max((1,2))
  cut=quantile(scores[c],g[c]);bg=scores[b]>cut;ok=[]
  for sign in [-1,1]:
   if kind=='common':
    v=sign*common[b]+amp
    ok.append((v.max(1)>cut)&(v.min(1)>=-cut)&~bg)
   else:
    for i in range(8):
     v=sign*local(lc[b]+sign*amp[None,:,None]*(np.eye(8)[i]-.125))
     ok.append((v[:,:,i].max(1)>cut)&(v[:,:,i].min(1)>=-cut)&((abs(v).max(1)>cut).sum(1)==1)&~bg)
  a=by(np.column_stack([bg,np.mean(ok,0)]),g[b])
  rows.append([kind,cut,by(scores[c]>cut,g[c]).mean(),*a.mean(0),*ci(a[:,1])])
 return rows
def stats(e,g):
 return by(np.stack([abs(e[:,0]),abs(e[:,1:]).mean(1),abs(e[:,:1]+e[:,1:]).mean(1)],-1),g)
def main():
 w,g,f,t=load();sig=key();x,y=signals(w);Y=block(center(y));pred={'native':native(t)}
 z=np.load('runs/s24_codex/actual96.npz')
 assert np.allclose(z['y'][:,[1,5],2:],Y)
 pred['prior_linear']=z['physics'][:,[1,5],2:]
 checks=[]
 for mode in jobs():
  assert (R/(mode+'.npz')).exists()
  q=np.load(R/(mode+'.npz'));assert q['sig']==sig and np.array_equal(q['t'],t)
  pred[mode]=q['pred'];checks.append([mode,1,float(q['err']),float(q['leak'])])
 b=f==2;tr=f==0
 for name,xx in [('load',x[:,:,:1]),('shaft',x[:,:,1:]),('coupled',x),('speed',x[:,:,:2]),('pressure',x[:,:,[0,2]]),('fuel',w[:,:,[1,2]]),('vane',w[:,:,[1,3]]),('both',w[:,:,[1,2,3]]),('inlet',w[:,:,[1,6,7]]),('all',np.concatenate([x,w[:,:,[2,3,6,7,8]]],-1))]:
  B=solve(bank(xx[tr]),y[tr],g[tr]);pred['linear_'+name]=np.concatenate([block(bank(xx[i:i+512]))@B for i in range(0,len(xx),512)])
 if 'residual' in pred:
  assert np.max(abs(fit(w,g,f)-solve(bank(x[tr]),y[tr],g[tr])))<1e-8
 for name in ['commonNP','commonP']:
  q=np.load(R/(name+'.npz'));assert q['sig']==sig+hashlib.sha256((D/'project28.py').read_bytes()).hexdigest() and np.array_equal(q['t'],t)
  assert q['leak']<1e-7
  pred[name]=q['pred']
  checks.append([name,0,0.,float(q['leak'])])
 pred['old_combined']=z['power'][:,[1,5],2:]
 for name,base,loc in [('pair','residual','native'),('pairNP','residual','coupled'),('simple','linear_coupled','native'),('simpleP','linear_load','native')]:
  pred[name]=np.concatenate([pred[base][:,:,:1],pred[loc][:,:,1:]],-1)
 result={};rows=[];mon=[];diff=[]
 for name,m in pred.items():
  e=Y-m
  for s in (1,2):
   for j,h in enumerate((32,96)):
    p=f==s;v=stats(e[p,j],g[p]);result[name,h,s]=v
    rows.append([name,s,h,len(v),p.sum(),*v.mean(0)])
  for row in monitor(e,g,f):mon.append([name,*row])
 for name,ref in [('commonNP','residual'),('commonNP','coupled'),('commonNP','simple'),('commonNP','pair'),('commonP','native'),('commonP','simpleP'),('commonP','old_combined'),('commonNP','commonP'),('pair','old_combined'),('pair','simple'),('lag9','coupled'),('residual','coupled'),('residual','linear_coupled'),('split','coupled'),('coupled','native'),('native','history'),('native','load'),('coupled','shaft'),('actuator','coupled'),('linear_coupled','linear_load'),('linear_all','linear_coupled'),('linear_coupled','linear_shaft'),('linear_both','linear_coupled'),('linear_inlet','linear_load')]:
  if not {name,ref}<=pred.keys():continue
  for h in (32,96):
   for j,nm in enumerate(('mean','local','probe')):
    d=result[name,h,2][:,j]-result[ref,h,2][:,j];diff.append([name,ref,h,nm,len(d),sum(d<0),d.mean(),*ci(d)])
 save('scores',rows,'method fold horizon groups windows mean local probe')
 save('gain',diff,'method base horizon target groups improved delta low high')
 save('alarms',mon,'method task threshold calibration background exact low high')
 save('checks',checks,'method compared_native prior_error leak')
 print('COMPLETE',len(checks))
if __name__=='__main__':main()
