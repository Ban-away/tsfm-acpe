from data11 import *
a=np.load(R/'hold.npz')
# Reconstruct the same seconds represented in data11, check uninterrupted support.
ts=tb.time.values.astype('datetime64[s]')[:,None]+np.arange(-256,161)*np.timedelta64(1,'s')
k=np.isfinite(raw).all(2)
t,ix=np.unique(ts[k],return_index=True);u=raw[k][ix]
rows=[];probes=[]
for h in (32,96):
 i=a['i'+str(h)]
 g=a['run'][i];q=split(a['time'][i],g)[2]
 j=np.searchsorted(t,a['time'][i])
 z=u[j[:,None]+np.arange(-64,h+1)]
 assert np.array_equal(a['pre'][i],z[:,:64])
 assert (np.ptp(z[:,48:,0],axis=1)<=1).all()
 d=z[:,63,0]-z[:,0,0]
 jumps=(abs(np.diff(z[:,:64,0],axis=1))>1)
 # Allow one short command transition in the first 48 s only.
 age=np.argmax(jumps[:,::-1],axis=1)+1
 span=64-age-np.argmax(jumps,axis=1)
 mask=q&(abs(d)>=60)&(span<=3)&(age>=16)
 Y=history(z);y=np.concatenate([z[:,:,1:2],Y[:,:,:3]],2)
 y=(y-y[:,56:64].mean(1,keepdims=True))*np.sign(d)[:,None,None]
 env=np.max(abs(np.lib.stride_tricks.sliding_window_view(y[:,64:97,0],4,axis=1).mean(2)),axis=1)
 for name,b in [('both',mask),('path10_up',mask&(env<=10)&(d>0)),('path10_down',mask&(env<=10)&(d<0)),('path20_up',mask&(env<=20)&(d>0)),('path20_down',mask&(env<=20)&(d<0)),('path10',mask&(env<=10)),('path20',mask&(env<=20)),('up',mask&(d>0)),('down',mask&(d<0)),('actual10',mask&(abs(y[:,93:97,0].mean(1))<=10)),('actual20',mask&(abs(y[:,93:97,0].mean(1))<=20))]:
  if not b.any():continue
  for s in [8,16,32,64,96]:
   if s>h:continue
   v=meanby(y[b,64+s-3:65+s].mean(1),g[b])
   delta=(z[:,64+s-3:65+s,-8:].mean(1)-z[:,56:64,-8:].mean(1))*np.sign(d[:,None])
   btemp=meanby(delta[b],g[b])
   loo=(btemp.sum(1,keepdims=True)-btemp)/7
   probes.append([h,name,s,b.sum(),sum(b&(d>0)),len(v),((btemp>0).sum(1)>=6).sum(),(loo.min(1)>0).sum(),*np.quantile(np.median(loo,0),[0,1])])
   rows.append([h,name,s,b.sum(),len(v),*np.median(v,axis=0),*(v>0).sum(0)])
p=pd.DataFrame(rows,columns='seconds direction end windows runs power speed pressure temperature pos_power pos_speed pos_pressure pos_temperature'.split())
p.to_csv(D/'relaxation.csv',index=False,float_format='%.7f')
print(p[(p.seconds==96)|(p.direction=='both')].round(3).to_string(index=False))

pd.DataFrame(probes,columns='seconds direction end windows up runs six_positive all_leave_one_positive min_median max_median'.split()).to_csv(D/'probes.csv',index=False,float_format='%.7f')
