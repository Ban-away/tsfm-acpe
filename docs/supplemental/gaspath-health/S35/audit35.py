"""Post hoc verification from saved predictions. No refit or cutoff selection."""
from common35 import *
def q99(z,g):
 # Invert the average empirical CDF over segments, independently of score35.
 c=np.unique(z)
 counts=np.zeros(len(c))
 for h in np.unique(g):
  a=z[g==h]
  counts+=np.bincount(np.searchsorted(c,a),minlength=len(c))/len(a)
 return c[np.searchsorted(np.cumsum(counts),.99*len(np.unique(g))-1.e-10)]
def run():
 guard=lock("audit35")
 d=data();pred=dict(np.load(R/'predictions.npz'))
 tab=pd.read_csv(D/'scores.csv').set_index(['method','phase'])
 cut=pd.read_csv(D/'limits.csv').set_index('method')
 checks=pd.read_csv(D/'probes.csv').query("budget=='family' and multiplier==1").set_index(['method','phase'])
 rows=[];ranges=[];sens=[]
 cal=d['p']==1;g=d['g'][cal]
 power=np.ptp(d['x'][:,:,0],axis=1);temp=np.ptp(d['x'][:,:320,3],axis=1)
 for phase in range(4):
  i=d['p']==phase
  ranges.append([phase,*np.quantile(power[i],[.5,.9,.99]),*np.quantile(temp[i],[.5,.9,.99])])
 for name,v in pred.items():
  r=d['y']-v
  lim=np.array([q99(abs(y),g) for y in r[cal].T])
  joint=q99(np.max(abs(r[cal])/lim,axis=1),g)
  assert np.allclose(np.r_[lim,joint],cut.loc[name],atol=1.e-9,rtol=0.)
  for phase in [1,2,3]:
   i=d['p']==phase
   b=r[i];f=d['g'][i];e=abs(b)
   bg=(e/lim>joint).any(1)
   rate=pd.DataFrame(np.c_[e,bg]).groupby(f).mean().values
   assert np.allclose(rate.mean(0),tab.loc[(name,phase),['speed','pressure','temperature','joint_bg']],atol=1.e-9,rtol=0)
   # Independently modify one target at a time and verify the signed event.
   hit=[]
   for j,amp in enumerate([20.,5.,1.]):
    pos=((b[:,j]+amp)/lim[j]>joint)&~bg
    neg=((b[:,j]-amp)/lim[j]<-joint)&~bg
    hit.append(pd.Series(.5*pos+.5*neg).groupby(f).mean().mean())
   assert np.allclose(hit,checks.loc[(name,phase),["speed","pressure","temperature"]],atol=1.e-9,rtol=0)
   loo=(rate.sum(0)-rate)/(len(rate)-1)
   rows.append([name,phase,len(f),len(rate),sum(bg),bg.mean(),rate[:,3].mean(),*np.quantile(loo[:,3],[0,1]),e[:,2].mean(),rate[:,2].mean(),*np.quantile(loo[:,2],[0,1])])
   for mask,label in [(power[i]>np.quantile(power[cal],.99),'upper'),(power[i]<=np.quantile(power[cal],.99),'rest')]:
    sens.append([name,phase,label,sum(mask),sum(bg[mask]),bg[mask].mean(),e[mask,2].mean()])
 write('crosscheck',rows,'method phase n groups alarms pooled_bg segment_bg low_bg high_bg pooled_T segment_T low_T high_T')
 write('ranges',ranges,'phase power50 power90 power99 temp50 temp90 temp99')
 write('excursion',sens,'method phase span n alarms pooled_bg pooled_T')
 # Random variants can be near-equivalent without using duplicate outputs.
 pairs=[]
 for key in ('','random_'):
  for x in ('split','decay','scaled'):
   delta=np.abs(pred[key+x]-pred[key+'whole'])
   pairs.append([key+x,*np.mean(delta,axis=0),*np.max(delta,axis=0)])
 write('differences',pairs,'method mean_N mean_P mean_T max_N max_P max_T')
 print('verified',len(pred))
if __name__=='__main__':run()
