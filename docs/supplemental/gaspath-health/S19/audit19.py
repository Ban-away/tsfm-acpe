from review19 import *
def verify():
 lock=guard('verify');rows=[];checks=[];corr=[]
 for H in [96,32]:
  v,a,i,t,s,y=data(H);g=a[i,1];tr,cal,test=[a[i,2]==k for k in range(3)]
  assert all(set(g[tr]).isdisjoint(set(g[x])) for x in [cal,test]) and set(g[cal]).isdisjoint(set(g[test]))
  assert (np.diff(a[:,0])>H+64).all()
  w=weighted(g[tr])
  j=np.flatnonzero(test)[::11]
  def project(z,sc):
   x=z.astype(float)-np.average(z[tr].astype(float),axis=0,weights=w)
   if sc:
    sd=np.sqrt(np.average(x[tr]**2,axis=0,weights=w))
    x=x[:,sd>1e-6]/sd[sd>1e-6]
   return x/np.sqrt(np.average(np.linalg.norm(x[tr],axis=1)**2,weights=w))
  f=phys(v,i,t);base=project(f['base'],True)
  idx=np.flatnonzero(test)
  for end in np.unique(t):
   mask=test&(t==end);era=t[mask]
   b=i[mask]
   alt=v.copy();alt[:,65+end:]+=2500
   alt[:,64:,10:]+=2
   for mode in ['stage','sync','wrong','reverse','fixed']:
    assert np.array_equal(clocks(alt,b,era,mode),clocks(v,b,era,mode))
   altf=phys(alt,b,era)
   for k in f:assert np.array_equal(altf[k],f[k][mask])
   yy=alt[b,62+end:65+end,10:].mean((1,2))-alt[b,55:64,10:].mean((1,2))
   assert np.max(abs(yy-y[mask]-2))<1e-9
  # An offset present before and after the change disappears in the difference.
  y2=(v[i[:,None],t[:,None]+np.arange(62,65),10:]+2).mean((1,2))-(v[i,55:64,10:]+2).mean((1,2))
  assert np.max(abs(y2-y))<1e-9
  for prefix in (['','more'] if H==96 else ['']):
   models=dict(np.load(R/f'{prefix}model{H}.npz'));pred=dict(np.load(R/f'{prefix}pred{H}.npz'))
   assert set(models)==set(pred)
   if prefix:
    from memory19 import extended_light,extended,length
    ext=extended_light(v,i,t)
    f.update(memory_read=ext[:,:2],long_read=ext[:,2:])
    for end in np.unique(t):
     mask=test&(t==end);b=i[mask];era=t[mask];L=length(era)[0]
     alt=v.copy();alt[:,65+end:]+=2500;alt[:,64:,10:]+=2
     for mode in ['stage','sync','memory','slow']:
      assert np.array_equal(extended(alt,b,era,L,mode),extended(v,b,era,L,mode))
   for name,x in models.items():
    if name=='base':features=base
    else:
     if name in f:ex=project(f[name],True)
     else:
      key,mode=name.removeprefix('long_').split('_')
      rd=0 if key=='pre' else int(key[1])
      path=f'long{rd}_{mode}.npy' if prefix else f'emb{H}_{rd}_{mode}.npy'
      u=np.load(R/path,mmap_mode='r')
      ex=project(u.reshape(len(i),-1),False)
     features=np.c_[base,ex]/np.sqrt(2)
    beta=features[tr].T@x[1:];z=s[j]*(features[j]@beta+x[0])
    err=max(abs(z-pred[name][j]));assert err<1.e-6
    rows.append([H,name,len(z),err])
  z1=np.load(R/f'emb{H}_0_sync.npy',mmap_mode='r')
  z2=np.load(R/f'emb{H}_0_stage.npy',mmap_mode='r')
  for phase,m in [('early',test&(t<=32)),('later',test&(t>=48))]:
   if not m.any():continue
   sub=clocks(v,i[m],t[m],'sync')
   checks.append([H,phase,m.sum(),sum(np.ptp(sub[:,0],1)<.01),np.linalg.norm(z1[m]-z2[m],axis=-1).mean(),np.max(abs(y2-y))])
  if H!=96:continue
  pp=dict(np.load(R/'pred96.npz'));pp.update(dict(np.load(R/'morepred96.npz')))
  for k in ['pre_stage','pre_wrong','lowpass','long_pre_memory']:
   d=abs(pp[k][test]-pp['pre_sync'][test])
   corr.append([k,len(d),d.mean(),np.quantile(d,.95),np.max(d)])
 write('reconstruction',rows,'window model endpoints max_abs')
 write('integrity',checks,'window phase endpoints constant_command latent_distance invariant_error')
 write('displacement',corr,'model endpoints mean_difference p95_difference max_difference')
 print('COMPLETE',len(rows),max(r[-1] for r in rows))
if __name__=='__main__':verify()
