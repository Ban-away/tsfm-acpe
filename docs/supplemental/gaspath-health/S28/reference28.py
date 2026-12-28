"""Descriptive historical support and coverage. No matching on exhaust or on later outcomes."""
from evaluate28 import *
from scipy.spatial.distance import cdist
def main():
 w,g,f,t=load();x,y=signals(w)
 tr=f==0;b=f==2
 # Unit radius is a design convention, not a sensor tolerance.
 P=x[:,:,0];Z=P.reshape(len(P),10,16).mean(2)
 env=w[:,56:64,6:8].mean(1)
 scale=np.array([2.,.5])
 level=np.column_stack([P[:,56:64].mean(1),P[:,-8:].mean(1)])
 D0=cdist(env[b]/scale,env[tr]/scale,'sqeuclidean')
 dl=cdist(level[b],level[tr],'sqeuclidean')/2.
 dp=cdist(Z[b],Z[tr],'sqeuclidean')/10.
 ds=cdist((Z-Z[:,3:4])[b],(Z-Z[:,3:4])[tr],'sqeuclidean')/10.
 labels=g[tr];test=g[b]
 Yi=block(center(y))[:,1]
 Ya=y[:,-16:].mean(1)
 rows=[];gains=[]
 for width in [50.,100.,200.]:
  for label,m in [('ends',dl),('trajectory',dp),('shape',ds)]:
   d=np.sqrt(m/width**2+D0)
   # Every contributing period supplies exactly one nearest record.
   ids=np.stack([np.flatnonzero(labels==k)[d[:,labels==k].argmin(1)] for k in np.unique(labels)],axis=1)
   idx=np.arange(len(test))[:,None];dist=d[idx,ids]
   ids=ids[idx,np.argsort(dist,axis=1)[:,:3]];dist=d[idx,ids]
   ok=dist[:,-1]<=1.
   rows.append([int(width),label,len(test),int((dist[:,0]<=1).sum()),int(ok.sum()),len(set(test[ok])),by(ok,test).mean(),np.median(dist[:,-1])])
   if width==100:
    for kind,T in [('level',Ya),('increment',Yi)]:
     e=T[b]-np.median(T[tr][ids],1)
     for key,s in [('all',np.ones(len(test),bool)),('supported',ok)]:
      if s.any():gains.append([label,kind,key,s.sum(),len(set(test[s])),*stats(e[s],test[s]).mean(0)])
 save('history',rows,'power_scale profile windows one_run three_runs supported_groups balanced median_third')
 save('matches',gains,'profile target cohort points groups mean local probe')
 # Verify real lag by operating phase on established command-step windows.
 from data23 import arrays,select
 a=arrays();j=select(a,96);W=a['w'][j];v=channels(W);u=center(v)
 p=W[:,-8:,1].mean(1)-W[:,56:64,1].mean(1)
 keep=(a['f'][j]==2)&(abs(p)>=60)
 assert keep.sum()==182
 values=u[keep,64:,:3]/p[keep,None,None]*200;seg=a['g'][j][keep];p=p[keep]
 result=[]
 for label,q in [('up',p>0),('down',p<0),('all',abs(p)>0)]:
  for horizon in [32,64,96]:
   z=values[q,:horizon];end=z[:,-8:].mean(1)
   for ref,k in [('speed',0),('pressure',1)]:
    A=z[:,:,[k,2]];B=end[:,[k,2]]
    ok=A>=B[:,None,:]/2;cross=ok[:,2:]&ok[:,1:-1]&ok[:,:-2]
    h=cross.any(1).all(1)&(B>0).all(1)
    lag=np.diff(cross[h].argmax(1),axis=1).ravel()
    result.append([label,horizon,ref,len(z),h.sum(),len(set(seg[q][h])),sum(lag>0),*np.quantile(lag,[.1,.25,.5,.75,.9])])
 save('timing',result,'direction horizon reference events eligible groups later p10 p25 p50 p75 p90')
 print('COMPLETE')
if __name__=='__main__':main()
