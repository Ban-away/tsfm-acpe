from three_play import *
# Independently recover the measured temperature contrasts from eight absolute readings.
u=T[:,0,None]+T[:,1:]
assert np.max(abs(u.mean(1)-T[:,0]))<1e-8
assert np.max(abs(u-u.mean(1,keepdims=True)-T[:,1:]))<1e-8
for w in ws:
 j=I[te&(age>=w+5)]
 assert np.array_equal(q[j]-q[j-w],np.full(len(j),5*w))
 assert (s[j-w-5]==s[j]).all()
 a=u[j]-u[j-w]
 for k in range(8):
  b=a.copy();b[:,k]+=2
  r=b-b.mean(1,keepdims=True)
  e=(np.sum(r*r,axis=1)-8/7*r[:,k]**2)/7
  assert np.max(abs(e-np.delete(a,k,axis=1).var(1)))<1e-8
# Validate a subset of whole-stream alarms without injecting through the analytic profile.
cache,score,thr,rates,cut=make('all-pre','geo')
Z=np.zeros_like(T)
Z[ev]=np.mean([read('all','pre',sd)[:,[0,*range(3,11)]] for sd in [42,123,789]],axis=0)
a=pd.read_csv(D/'trio_all-pre_geo.csv')
for h in [1,6,24]:
 J=trials(h)
 for k,amp in [(1,2),(4,-2),(0,2)]:
  target=a.query("hours==@h and probe==@k and amp==@amp and horizon=='end'").iloc[0]
  mark=np.zeros(len(J),bool)
  for start in range(0,len(J),64):
   j=J[start:start+64];mask=np.arange(-293,j.shape[1])
   ix=np.maximum(j[:,0,None]+mask[None],0)
   B=u[ix].copy()
   B+=np.clip((mask-12)/(12*h),0,1)[None,:,None]*amp*(np.eye(8)[k-1] if k else np.ones(8))
   A=np.concatenate([B.mean(-1,keepdims=True),B-B.mean(-1,keepdims=True)],2)-Z[ix]
   smooth=np.mean(np.lib.stride_tricks.sliding_window_view(A,6,axis=1),axis=-1)
   votes=np.zeros((*j.shape,9),bool);match=np.zeros(j.shape,bool)
   for w in ws:
    _,mu,var,_,valid=cache[w]
    d=A[:,293:]-A[:,293-w:-w]
    if w>6:d[:,:,1:]=(smooth[:,288:]-smooth[:,288-w:-w])[:,:,1:]
    e=np.stack([d[:,:,1:].var(-1)]+[np.delete(d[:,:,1:],i,axis=-1).var(-1) for i in range(8)],-1)
    z=(d-mu)/np.sqrt(var+e)
    z[~valid[j]]=0
    z=triple(z)
    votes|=abs(z)>thr
    match|=z[:,:,k]*np.sign(amp)>thr
   bg=rising(score[j]>thr)[:,12:13+12*h].any(1)
   on=rising(votes.any(2))[:,12:13+12*h]
   ii=np.arange(len(j));tt=on.argmax(1)+12
   good=on.any(1)&~bg&match[ii,tt]
   if k:good&=votes[ii,tt,1:].sum(1)==1
   mark[start:start+len(j)]=good
  assert mark.sum()==target.correct
  assert abs(by(mark.astype(float),s[J[:,0]]).mean()-target.run_rate)<1e-8
 print('passed',h,len(J))
