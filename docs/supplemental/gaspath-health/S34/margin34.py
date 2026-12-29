from stage34 import *
import accum34 as ac
def minimum(x,g,c):
 z=c-x
 d=np.divide(z,g,out=np.where(z<0,-np.inf,np.inf),where=g>0)
 return np.maximum(d[:,1:],d[:,:-1]).min(1)
def main():
 h=lock('margin')
 ac.slow33.write=ac.check_existing
 x,G,g,a,p,j,models,Q,use,threshold,ng,t0=ac.slow33.prepare()
 series=ac.signal(models['level'][3],models['matched'][3],True,g[j])
 starts,at,inc=ac.windows(x,G,g,a,p,j,models,ng,t0,34)
 te=p[starts]==2
 obs=pd.read_csv(D/'accum_summary.csv')
 ref=lambda x:ac.slow33.sign(np.stack([x[:,:-1],x[:,1:]],2))
 rows=[];checks=[]
 for k in ['level','matched','dual']:
  z=series[k][at];b=abs(ref(z)).max(1)
  c=ac.slow33.wq(b[~te],ac.slow33.wt(g[starts[~te]]),.9)
  z=z[te];g0=inc[k];wt=ac.slow33.wt(g[starts[te]]);quiet=b[te]<=c
  assert abs(g0[:,0]).max()<1e-10 and g0.min()>-1e-10 and g0.max()<1+1e-10
  g0=np.clip(g0,0,1);ideal=np.ones_like(g0);ideal[:,0]=0
  for amp in [.5,1.,2.]:
   good=[];limit=[]
   for sign in [-1,1]:
    def direct(impact):
     score=ref(z+sign*amp*impact)*sign
     fired=abs(score)>c
     signal=score[np.arange(len(z)),fired.argmax(1)]
     assert not (quiet&(signal< -c)).any()
     return quiet&(signal>c)
    current=quiet&(amp>minimum(sign*z,g0,c))
    upper=quiet&(amp>minimum(sign*z,ideal,c))
    assert np.array_equal(direct(g0),current) and np.array_equal(direct(ideal),upper)
    assert np.all(~current|upper)
    good.append(current);limit.append(upper)
   A=np.mean(good,0);B=np.mean(limit,0)
   V=np.c_[~quiet,quiet-B,B-A,A,B,good[0]&good[1],limit[0]&limit[1]]
   assert np.all(V>=0) and np.allclose(V[:,:4].sum(1),1)
   ans=wt@V
   rows.append([k,amp,c,len(z),len(set(g[starts[te]])),*ans])
   if amp<=1:
    src=obs[(obs.method==k)&(obs.rule=='calibrated')&(obs.amp==amp)]
    err=max(abs(src[src.metric==key].point.item()-val) for key,val in zip(['response','background','both'],ans[[3,0,5]]))
    assert err<1e-8
    checks.append([k,amp,err])
 write('margin',rows,'method amplitude threshold starts groups background unreachable limited success upper both both_upper')
 write('margin_check',checks,'method amplitude error')
if __name__=='__main__':main()
