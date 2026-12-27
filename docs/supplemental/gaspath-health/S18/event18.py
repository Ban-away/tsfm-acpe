from evaluate18 import *
def run():
 lock=guard('event')
 with np.load(R/'focused_seconds.npz') as data:p=int(data['anchor']);sec=data['v'];cols=data['cols'].tolist()
 i=np.searchsorted(q,p)
 assert q[i]-p<5 and s[i]==s[i-12] and s[i]==s[i+288]
 relative=q-p
 j=I[(s==s[i])&(relative>=0)&(relative<=1440)&(age>=301)]
 ref=j-288
 X,e=allpairs('pre')
 rows=[]
 for m in ['base','speed','pressure','mech','linear','combined','boundary']:
  fun=predictor('pre',m);v=e-fun(X);mu,w,alert=calibration(v[:,None],.005,1.5)
  a=j[alert[j]];assert len(a)
  rows.append([m,relative[j[0]],relative[a[0]],len(a),len(j),np.median(abs(v[a])),np.sum(relative[a]<60)])
 save('event',rows,'method first_eligible_min first_confirm_min alerts points median_abs_alert first_hour')
 # Check pre-event and post-event clock coverage and the phase of a potential delayed reference.
 r=I[(s==s[i])&(age>=301)&(relative>=0)]
 status=calibration(e[:,None],.005,1.5)[2]
 out=[]
 for label,l,u in [('during',0,1440),('day_after',1440,2880),('later',2880,9999999)]:
  m=r[(relative[r]>=l)&(relative[r]<u)]
  if len(m):out.append([label,len(m),status[m].mean(),np.median(abs(e[m])),np.sum(abs(e[m])>10)])
 save('after',out,'period points occupancy median_abs count_above10')
 # Independent timing statistic from maximum sustained 10-second change in a +/- 60 s search.
 z=[]
 for k in [262,60,86,487,279,*cols[12:]]:
  u=sec[:,cols.index(k)]
  for h in [5,10,20]:
   b=np.arange(540,661)
   a=u[b[:,None]-np.arange(1,h+1)].mean(1)
   t=u[b[:,None]+np.arange(h)].mean(1)
   peak=np.argmax(abs(t-a));z.append([k,h,b[peak]-600,t[peak]-a[peak]])
 save('peak',z,'channel width offset_seconds change')
 print('COMPLETE')
if __name__=='__main__':run()
