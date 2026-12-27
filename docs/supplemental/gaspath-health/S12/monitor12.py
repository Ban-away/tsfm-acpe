from fit12 import *
from itertools import combinations
def decompose(e,center):
 if center=='median':b=np.median(e,axis=-1,keepdims=True)
 else:b=e.mean(-1,keepdims=True)
 return np.concatenate([b,e-b],axis=-1)
def confirm(z):
 return np.where(z[...,1:,:]*z[...,:-1,:]>0,np.sign(z[...,1:,:])*np.minimum(abs(z[...,1:,:]),abs(z[...,:-1,:])),0)
def threshold(x,b,q=.95):
 i=np.argsort(x)
 return x[i[np.searchsorted(weights(b)[i].cumsum(),q)]]
def reference(r,mode):
 e=decompose(r,mode)
 loc=np.median(e[tr],0)
 scale=np.maximum(.02,np.median(abs(e[tr]-loc),0)*1.4826)
 p=abs(confirm((e-loc)/scale)).max((1,2))
 return loc,scale,p,threshold(p[ca],g[ca])
def perturb():
 change=np.arange(1,129).reshape(8,16).mean(1)/128
 for size,name in [(1,'one'),(2,'two'),(8,'common')]:
  patterns=np.array([np.isin(np.arange(8),i) for i in combinations(range(8),size)])
  truth=np.zeros((len(patterns),9))
  if size==8:truth[:,0]=1
  else:truth[:,1:]=patterns
  for amp in [.5,1.,2.]:
   yield name,amp,np.concatenate([patterns,-patterns.astype(float)])[:,None,:]*change[None,:,None]*amp,np.concatenate([truth,-truth])
def score(e,truth,cut,clean):
 flag=np.sign(e)*(abs(e)>cut)
 # Match the complete signed support of all confirmed channels over the full window.
 # Earlier confirmations of additional channels are also counted.
 target=truth[:,None,None,:]
 found=np.any(flag!=0,axis=2)
 absent=(target[:,:,0,:]==0)
 exact=np.all((found!=absent),axis=2)&np.all((flag==0)|(flag==target),axis=(2,3))
 correct=exact&clean[None,:]
 alarm=found.any(2)&clean[None,:]
 return correct,alarm
def run():
 pred=np.load(R/'pred.npz')
 records=[];checks=[];local=[];comparison={};detail=[];leave=[]
 for mode in ['median','mean']:
  for k in pred.files:
   if mode=='mean' and k not in ['persistence','ridge_split','0_directed','0_full','0_raw','mean128','0_directed_sat']:continue
   r=y-pred[k]
   loc,scale,p,cut=reference(r,mode)
   clean=p[te]<=cut
   bg=by((~clean).astype(float),g[te])
   checks.append([k,mode,cut,avg((p[ca]>cut).astype(float),g[ca]),bg.mean(),sum(~clean),sum(bg>0)])
   for tag,amp,delta,truth in perturb():
    z=(decompose(r[None,te]+delta[:,None],mode)-loc)/scale
    e=confirm(z)
    ok,al=score(e,truth,cut,clean)
    vals=by(ok.mean(0),g[te])
    anynew=avg(al.mean(0),g[te])
    comparison[k,mode,tag,amp]=vals
    records.append([k,mode,tag,amp,len(ok),bg.mean(),anynew,vals.mean(),anynew-vals.mean()])
    if tag=='one' and amp==1:
     for i in range(8):
      local.append([k,mode,i+1,avg(ok[[i,i+8]].mean(0),g[te])])
    if amp==1 and k in ['persistence','0_directed','0_raw','0_full','ridge_split','mean128','0_directed_sat','ridge','0_uni'] and mode=='median':
     out=[]
     for unit in np.unique(g[ca]):
      m=ca&(g!=unit);t0=threshold(p[m],g[m])
      good=p[te]<=t0;v=score(e,truth,t0,good)[0]
      out.append([avg((~good).astype(float),g[te]),avg(v.mean(0),g[te])])
     leave.append([k,tag,*np.min(out,0),*np.max(out,0)])
 for (k,mode,tag,amp),v in comparison.items():
  for base in ['persistence','ridge_split','0_raw','0_full','0_separate','0_directed','mean128','0_uni']:
   d=v-comparison[base,'median',tag,amp]
   lo,hi=np.quantile(np.random.default_rng(128).choice(d,size=(5000,len(d))).mean(1),[.025,.975])
   detail.append([k,mode,base,tag,amp,len(d),sum(d>0),d.mean(),lo,hi])
 for name,z,c in [('monitor',records,'method center kind amplitude scenarios background any_new exact_new wrong_new'),('reference',checks,'method center cutoff calibration background count runs'),('probe',local,'method center probe exact_new'),('monitor_pairs',detail,'method center reference_median kind amplitude runs better delta low high'),('sensitivity',leave,'method kind min_bg min_exact max_bg max_exact')]:
  a=pd.DataFrame(z,columns=c.split());a.to_csv(D/(name+'.csv'),index=False,float_format='%.8f')
  if name=='monitor':
   print(a[(a.center=='median')&(a.amplitude==1)&~a.method.str.startswith(('1','2','3'))].pivot(index=['method','background'],columns='kind',values='exact_new').round(4).to_string())
if __name__=='__main__':run()
