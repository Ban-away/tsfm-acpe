from score13 import *
def verify():
 assert not set(G[F<2])&set(G[F>=2])
 assert not set(g[tr])&set(g[ca])
 u=np.sort(np.r_[t,A['t']])
 assert np.min(np.diff(u))>=np.timedelta64(300,'s')
 m=pd.read_pickle(v4/'minmask.pkl')
 times=np.r_[t,A['t']][:,None]+np.arange(5)*np.timedelta64(1,'m')
 mm=m.reindex(times.flatten())
 assert mm.usable.all() and np.array_equal(mm.segment.values.reshape(len(G),5),np.repeat(G[:,None],5,axis=1))
 assert np.isfinite(V).all() and (V[:,:,1]>=1200).all()
 assert np.array_equal(phase(inputs(V))[:,7],S)
 p=np.load(R/'compare.npz')
 for j in range(8):
  v=V[:10].copy();v[:,128:,10:]+=123
  v[:,144+16*j:]=0
  assert np.allclose(cond(v)[:,j],X[:10,j])
  assert np.array_equal(exposure(v)[:,j],exposure(V[:10])[:,j])
  for mech in ['power','pressure']:
   assert np.allclose(local(v,mech,8)[:,j],local(V[:10],mech,8)[:,j])
 check=[]
 a1=pd.read_csv(D/'online_errors.csv')
 a2=pd.read_csv(D/'online_results.csv')
 for k in p.files:
  for f in [2,3]:
   q=F==f
   ref=a1[(a1.method==k)&(a1.period==f)&(a1.phase=='all')].probe.item()
   err=pd.Series(abs(Y[q]-p[k][q]).mean((1,2))).groupby(G[q]).mean().mean()
   check.append(abs(err-ref))
 print('error',len(check),max(check));assert max(check)<1e-7
 vals=[];checks=[]
 for k in ['history','power8','pressure8','cov_live','cov_full','contrast_live','joint_live','local_full','global']:
  r=Y-p[k]
  loc,den,bg,th=calibrate(r,np.maximum(1,exposure(V)/60))
  for f in [2,3]:
   q=F==f;groups=G[q]
   t0=T[q,128:].reshape(q.sum(),8,16,8).mean(2)
   for typ,dims,truth in attacks():
    # Compute changes on absolute 16 s means, then independently compare positive and negative crossings.
    e=t0[None]+dims[:,None,None,:]*(np.arange(1,129).reshape(8,16).mean(1)[None,None,:,None]/128)-B[q]-p[k][q]
    c=np.median(e,axis=3,keepdims=True)
    u=(np.concatenate([c,e-c],3)-loc)/den[q]
    pos=np.minimum(u[:,:,1:],u[:,:,:-1]).max(2)
    neg=np.minimum(-u[:,:,1:],-u[:,:,:-1]).max(2)
    for quant in [.90,.95,.975]:
     cut=levels(bg[:len(y)],ca,q=quant)['phase95']
     v=cut[S[q]]
     good=((pos>v[None,:,None])==(truth[:,None,:]>0)).all(2)&((neg>v[None,:,None])==(truth[:,None,:]<0)).all(2)
     flag=bg[q]>v
     correct=(good&~flag).mean(0)
     result=pd.Series(correct).groupby(groups).mean().mean()
     vals.append([k,f,typ,quant,avg((bg[:len(y)][ca]>cut[s[ca]]).astype(float),g[ca]),flag.sum(),avg(flag.astype(float),groups),result])
     if quant==.95:
      ref=a2[(a2.method==k)&(a2.period==f)&(a2.kind==typ)&(a2.amp==1)&(a2['shape']=='ramp')].exact_new.item()
      checks.append(abs(result-ref))
 print('replay',len(checks),max(checks));assert max(checks)<1e-7
 pd.DataFrame(vals,columns='method period kind quantile calibration count background exact_new'.split()).to_csv(D/'budgets.csv',index=False,float_format='%.8f')
 print('COMPLETE')
if __name__=='__main__':verify()
