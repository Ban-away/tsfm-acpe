from summary21 import *
def confidence(x,y):
 d=x-y
 ci=np.quantile(np.random.default_rng(202121).choice(d,(5000,len(d))).mean(1),[.025,.975])
 return [len(x),sum(d>0),x.mean(),y.mean(),d.mean(),*ci]
def main():
 lock=guard('audit')
 d=load();j,est,play=get(d)
 w=dict(np.load(R/'Bweights.npz'))
 ix=j[:,None]+np.arange(-48,0);prev=d['err'][ix]
 for k,v in w.items():est[k]=(v*prev).sum(1)
 g=d['grp'][j];start=d['step'][j];cal=d['period'][j]==1;te=~cal
 # Independently calculate confirmation signs and thresholds using adjacent pairs only.
 valid=np.flatnonzero(start>48)
 assert np.all(g[valid]==g[valid-1])
 assert np.all(d['step'][ix]+np.arange(48,0,-1)==start[:,None])
 truth=pd.read_csv(D/'Bbackground.csv')
 obs={};metrics={};rows=[];paired=[];case=[];control=[]
 for k,v in est.items():
  err=d['err'][j]-v
  on=err[valid];last=err[valid-1];z=np.where(on*last>0,np.sign(on)*np.minimum(abs(on),abs(last)),0)
  c=cal[valid]
  cut=np.sort(abs(z[c]))[int(np.ceil((sum(c)-1)*.99))]
  hit=abs(z)>cut
  u=truth.query("method==@k and budget=='one' and subset=='all'").iloc[0]
  assert abs(u.threshold-cut)<1e-7 and abs(by(hit[~c],g[valid[~c]]).mean()-u.bg)<1e-7
  obs[k]=(err,cut)
  for label,flag in [('all',te),('moving',te&d['move'][j]),('small',te&~d['move'][j]),('without_case',te&~d['case'][j])]:
   m=flag[valid]
   metrics[k,label,'mae']=by(abs(on[m]),g[valid[m]])
   metrics[k,label,'background']=by(hit[m],g[valid[m]])
  t=d['case'][j[valid]];case.append([k,t.sum(),np.median(on[t]),hit[t].mean()])
 for k in ('bounded','strict'):
  for other in ['fixed','kernel_trend','kernel20','uniform20','signedKernel','zeroKernel','level','trend','randB','tiny','frozen','strict']:
   if k==other:continue
   for sub in ['all','moving','small','without_case']:
    for met in ['mae','background']:
     paired.append([k,other,sub,met,*confidence(metrics[k,sub,met],metrics[other,sub,met])])
 # Direct replay by time in every 72-hour, 2-degree trial. Reconstruct the residual after each write.
 table=pd.read_csv(D/'Bresponse.csv')
 a=np.load(R/'trials.npz')['a'];a=a[a[:,2]==72];segs=a[:,3]
 for k in ['bounded','strict','kernel20','uniform20','signedKernel','tiny','frozen','randB','zeroKernel','cap10','cap40','fixed','trend','level']:
  err,cut=obs[k];z0=np.zeros_like(err)
  z0[valid]=np.where(err[valid]*err[valid-1]>0,np.sign(err[valid])*np.minimum(abs(err[valid]),abs(err[valid-1])),0)
  result=[];tobs=[]
  for n,(pos,length,hr,id0,off) in enumerate(a):
   q=np.searchsorted(j,pos)+np.arange(length)
   assert np.array_equal(j[q],np.arange(pos,pos+length))
   direct=[]
   for sign in (-1,1):
    if k in w:
     buf=d['err'][pos-48:pos].tolist();scores=[]
     for t,col in enumerate(q):
      shift=2*min(1,(t+.5)/144) if t<288 else 0
      y=d['err'][pos+t]+sign*shift
      scores.append(y-w[k][col]@np.asarray(buf[-48:]));buf.append(y)
     y=np.array(scores)
    else:
     idx=np.load(R/'trials.npz');m=idx['k']==np.flatnonzero((idx['a'][:,0]==pos)&(idx['a'][:,2]==hr))[0]
     y=d['err'][j[q]]+sign*2*idx['p'][m,-1]-play[k][2*sign][m]
    good=(sign*y>cut)
    eligible=abs(z0[q])<=cut
    confirmed=good[1:]&good[:-1]&eligible[1:]
    opposite=(sign*y< -cut)
    rev=(opposite[1:]&opposite[:-1]&eligible[1:])[287:]
    reverse_times=np.flatnonzero(rev)
    quiet=abs(y[288:]-err[q[288:]])<=.1
    # hours until the influence stays below 0.1 C for the remaining sample, capped at 24.5 hours
    dur=(np.flatnonzero(~quiet)[-1]+2)*.5 if not quiet.all() else .5
    direct.append([confirmed[143:287].mean(),confirmed[286],rev.any(),dur])
   result.append(np.mean(direct,0))
  values=by(np.array(result),segs)
  ref=table.query("method==@k and budget=='one' and subset=='all' and amplitude==2 and ramp_hours==72").iloc[0]
  assert np.max(abs(values.mean(0)[:3]-ref[['plateau','correct72','reverse']].to_numpy(float)))<1e-7
  for i,name in enumerate(['plateau','correct72','reverse','return_time']):metrics[k,'trial',name]=values[:,i]
  control.append([k,len(a),len(set(segs)),*values.mean(0)])
 for k in ['bounded','strict']:
  for k0,sel,metric in metrics:
   if k0!=k and sel=='trial':paired.append([k,k0,'trial',metric,*confidence(metrics[k,sel,metric],metrics[k0,sel,metric])])
 write('contrasts',paired,'method reference cohort metric segments higher score baseline delta low high')
 write('case',case,'method endpoints median_residual confirmed')
 write('sequential',control,'method trials segments plateau correct72 reverse recovery_hours')
 # Screen the first 24 h, independently of any later observation.
 heads=np.flatnonzero(d['step']==0);orig=d['r'][heads[:,None]+np.arange(48)]
 gap=orig[:,24:].mean(1)-orig[:,:24].mean(1)
 period=d['period'][heads];focus=d['case'][heads];cut=np.quantile(abs(gap[period==0]),.95,method='higher')
 for label,m in [('fit',period==0),('calibration',period==1),('late',period==2),('case',focus)]:
  rows.append([label,m.sum(),cut,sum(abs(gap[m])>cut),np.median(abs(gap[m])),np.max(abs(gap[m]))])
 write('startup',rows,'subset segments cut flagged median_absolute max_absolute')
 print('COMPLETE',len(est),len(a))
if __name__=='__main__':main()
