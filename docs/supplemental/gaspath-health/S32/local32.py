from base32 import *
def main():
 h=lock('local');folder=Path('runs/s31_codex')
 x=dict(np.load(folder/'extend.npz'));s=np.load(folder/'short.npz')
 v=np.load(folder/'estimates.npz');G=np.flatnonzero(s['long']);g=x['g']
 j=np.flatnonzero(x['step']==0)[G,None]+np.arange(24)
 assert np.all(g[j]==G[:,None]) and np.all(np.diff(x['minute'][j],axis=1)==65)
 p=x['period'][j[:,0]];cal=p==1;te=p==2
 k=np.arange(4,21)
 def scores(y):
  w=np.column_stack([np.zeros(len(y)),y.cumsum(1)])
  q=np.stack([(w[:,k+a]-2*w[:,k]+w[:,k-a])/a for a in [2,3,4]])
  return np.concatenate([q,np.median(q,0,keepdims=True)])
 rows=[];summary=[];gaps=[]
 for tag in ['raw','constant','plain','tangent','random']:
  y=(x['y']-v[tag])[j]
  a=scores(y);z=abs(a).max(2)
  cut=np.quantile(z[:,cal],.9,axis=1,method='higher')
  bg=z[:,te]>cut[:,None]
  for amp in [.5,1.,2.]:
   for ramp in [0,6]:
    events=[]
    for onset in [6,9,12,15,18]:
     t=65*np.arange(24)[:,None]+np.arange(64)-60*onset
     b=amp*(np.clip((t+.5)/(60*ramp),0,1) if ramp else 1.*(t>=0)).mean(1)
     hits=[]
     for sign in [-1,1]:
      scan=sign*scores(y[te]+sign*b);i=abs(scan).argmax(2)
      value=np.take_along_axis(scan,i[:,:,None],axis=-1)[:,:,0]
      valid=abs(k[i]*65-60*(onset+ramp*.5))<=130
      hits.append((value>cut[:,None])&~bg&valid)
     for r,key in enumerate(['two','three','four','median']):
      rows.append([tag,key,amp,ramp,onset,cut[r],sum(bg[r]),sum(hits[0][r]),sum(hits[1][r]),sum(hits[0][r]&hits[1][r])])
     events.append(.5*hits[0]+.5*hits[1])
    val=np.mean(events,axis=0)
    if tag=='raw':gaps.append(val)
    for r,key in enumerate(['two','three','four','median']):
     q0=val[r]-gaps[int(amp==1)*2+int(amp==2)*4+int(ramp==6)][r]
     summary.append([tag,key,amp,ramp,cut[r],sum(bg[r]),val[r].mean(),q0.mean(),*ci(q0)])
 write('local',rows,'method width amp ramp onset cut background_runs negative_runs positive_runs both_runs')
 write('local_summary',summary,'method width amp ramp cut background_runs fraction delta_raw low high')
 print('complete')
if __name__=='__main__':main()
