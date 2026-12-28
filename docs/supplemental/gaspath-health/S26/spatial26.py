"""Additional, post-hoc check. Detect a localized change after accounting for correlated exhaust responses."""
from alarm26 import *
def metric(z,kind,grp):
 # Eight spatial contrast templates on the zero-sum subspace.
 V=np.eye(8)-np.ones((8,8))/8
 if kind=='identity':return V
 u=z.reshape(-1,8)
 g=grp.repeat(2)
 _,inv,n=np.unique(g,return_inverse=True,return_counts=True)
 wt=1/n[inv]/len(n)
 lim=4*np.median(abs(u),0).clip(.01)
 u=np.clip(u,-lim,lim)@V
 u-=wt@u
 cov=(u.T*wt)@u
 A=.8*cov+.2*np.eye(8)*np.trace(cov)/8
 M=np.linalg.solve(A,V)
 # Unit response for the matching single probe, same 7/8 sensitivity as raw contrasts.
 M*=((7/8)/np.diag(V@M))
 assert np.allclose(np.diag(V@M),7/8)
 return M
def run():
 guard=lock('spatial')
 a=data();L=dict(np.load(R/'reference.npz'));s=dict(np.load(R/'short.npz'));j=L['j']
 g=a['grp'][j];f=a['period'][j];age=a['step'][j];idx=np.searchsorted(s['i'],j)
 valid=age>=51;c=valid&(f==1);b=valid&(f==2)
 aligned=np.load(R/'aligned.npz')
 meta={'f':aligned['f'],'g':aligned['g'],'power':s['movement']}
 tr=dict(np.load(S/'trials.npz'));sel=np.flatnonzero(tr['a'][:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==k) for k in sel]);loc=np.searchsorted(j,tr['j'][ii])
 q=loc[:,144:288].ravel();groups=g[q];active=meta['power'][idx]>=60
 output=[];tables=[];scores={};summary=[];intervals=[]
 t=np.arange(96)+.5
 cases={'step':np.ones_like(t),'delayed':(t>=39)*1.,'ramp':t/96}
 for method in ('power','triple','dual','linear'):
  err=s[method];h=normalize(meta,err)[idx]
  for variant in ('original','unscaled','spatial','stratified'):
   d=err[idx]/h
   mat=np.repeat(np.eye(8)[None],len(j),axis=0)
   if variant!='original':
    for k in [False,True]:
     train=(meta['f']==0)&((meta['power']>=60)==k)
     B=metric(err[train,:,3:],'identity' if variant=='unscaled' else 'full',meta['g'][train])
     mat[active==k]=B
    d[:,:,3:]=err[idx,:,3:]@mat
   v=slow(L['transport']);pr=np.roll(v,1,axis=0)
   z=np.column_stack([quick(d),levels(two(v,pr))])
   sc=percentile(z[c],g[c])
   mult=np.ones(len(j))
   if variant=='stratified':
    for k in [False,True]:
     use=c&(active==k);mult[active==k]=percentile(z[use,3:4],g[use])[0]/sc[3]
    z[:,3]/=mult
   cut=sc*percentile((z/sc).max(1)[c,None],g[c])[0]
   flags=(z>cut).any(1)
   ok=b&~a['case'][j]
   summary.append([method,variant,by(flags[c],g[c]).mean(),by(flags[b],g[b]).mean(),by(flags[ok],g[ok]).mean(),by(flags[b&active],g[b&active]).mean(),sum(flags[b]),sum(flags[b&a['case'][j]]),sum(((z>cut)[:,3])&b),cut[4]])
   # A single affected probe relative to the other seven; delayed and gradual alternatives have the same final amplitude.
   for shape,w in cases.items():
    patch=np.array([w[16:32].mean(),w[80:96].mean()])
    hits=[];pure=[]
    for probe in range(8):
     for sign in (-1,1):
      contrast=np.eye(8)[probe]-.125
      shift=(sign*2*patch[:,None])*contrast
      local=d[q,:,3:]+(shift[None]/h[q,:,3:] if variant=='original' else shift[None]@mat[q])
      z1=sign*local[:,:,probe].max(1) if sign>0 else -local[:,:,probe].min(1)
      new=(~flags[q])&(z1>cut[3]*mult[q])
      extra=(np.max(abs(local),axis=1)>cut[3]*mult[q,None]).sum(1)>1
      hits.append(new);pure.append(new&~extra)
    a0=np.mean(hits,0);a1=np.mean(pure,0)
    for stratum,select in [('all',np.ones(len(q),bool)),('changing',active[q]),('small',~active[q])]:
     scores[method,variant,shape,stratum]=by(a0[select],groups[select])
     output.append([method,variant,shape,stratum,sum(select),len(set(groups[select])),by(a0[select],groups[select]).mean(),by(a1[select],groups[select]).mean()])
 for key,item in scores.items():
  m,variant,shape,strat=key
  for base in (['original','unscaled'] if variant in ('spatial','stratified') else []):
   e=item-scores[m,base,shape,strat]
   intervals.append([m,variant,base,shape,strat,len(e),sum(e>0),e.mean(),*interval(e)])
 write('spatial',output,'model rule shape stratum points groups local_detect without_other_local')
 write('spatial_bg',summary,'model rule calibration late without_focus changing positives focus local_hits common_cut')
 write('spatial_gain',intervals,'model rule baseline shape stratum groups improved difference low high')
 print('COMPLETE spatial')
if __name__=='__main__':run()
