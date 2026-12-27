from review10 import *
rows=[];comp=[];sensitivity=[]
for h in [32,96]:
 ids,ss,g,(tr,ca,te),Y,P,H=align(h)
 saved=np.load(R/f'continuation{h}.npz')
 cmd=tb.step.values[ids]
 curve=meanby((raw[ids[tr],256:257+h,9]-raw[ids[tr],248:256,9].mean(1,keepdims=True))*200/cmd[tr,None],g[tr]).mean(0)
 # First-order delay approximation using the slope of the fit-period response only.
 smooth=np.convolve(np.pad(curve,(2,2),mode='edge'),np.ones(5)/5,'valid')
 slope=-np.gradient(smooth)[ss]
 response=raw[ids,256:257+h,9]
 tests={}
 for r in [2,4,6,8,12]:
  tests['lag'+str(r)]=response[:,np.maximum(0,ss-r)]-response[:,ss]
 for tau in [4,8]:
  f=response.copy();alpha=np.exp(-1/tau)
  for j in range(1,h+1):f[:,j]=alpha*f[:,j-1]+(1-alpha)*response[:,j]
  tests['filter'+str(tau)]=f[:,ss]-response[:,ss]
 tests['gain80']=-.2*Y[:,:,2]
 tests['gain120']=.2*Y[:,:,2]
 tests['rise1']=np.clip(ss/32,0,1)[None,:]
 tests['drop1']=-tests['rise1']
 tests['constant']=np.zeros_like(Y[:,:,2])
 models=['phys','combined','combined_history_0','combined_uni0','combined_group0','combined_decay']
 stats={}
 for model in models:
  residual=Y[:,:,2]-saved[model][:,:,2]
  scale=meanby(abs(residual[ca]),g[ca]).mean(0).clip(.05)
  for rule in ['max','slope','orthogonal']:
   direction=slope/scale
   if rule=='orthogonal':
    nuisance=curve[ss]/scale
    direction=direction-nuisance*(nuisance@direction)/(nuisance@nuisance)
   def score(e):
    if rule=='max':return abs(e).max(1)
    return np.sign(cmd)*((e/scale)@direction)/np.linalg.norm(direction)
   base=score(residual)
   th=crit(base[ca],g[ca])
   bg=base>th
   def agg(b):return meanby(b[te].astype(float),g[te])
   cut=np.array([crit(base[ca&(g!=i)],g[ca&(g!=i)]) for i in np.unique(g[ca])])
   def evaluate(score):return meanby(score[te].astype(float),g[te])
   for name,change in tests.items():
    affected=score(residual+change)
    process=affected>th
    rate=agg(process&~bg)
    stats[model,rule,name]=rate
    # Probability of a greater score for a disturbed than an independently sampled clean record.
    # Both samples are weighted equally by segment.
    i,ix,cnt=np.unique(g[te],return_inverse=True,return_counts=True)
    wt=1/cnt[ix]/len(i)
    delta=affected[te,None]-base[te][None,:]
    auc=wt@((delta>0)+.5*(delta==0))@wt
    rates=evaluate((affected[:,None]>cut)&(base[:,None]<=cut)).mean(0)
    bg_rates=evaluate(base[:,None]>cut).mean(0)
    seg_change=agg(process&~bg)
    sensitivity.append([h,model,rule,name,*ci(seg_change),sum(seg_change>0),rates.min(),rates.max(),bg_rates.min(),bg_rates.max()])
    rows.append([h,model,rule,name,th,agg(bg).mean(),agg(process).mean(),rate.mean(),agg(bg&~process).mean(),auc])
 for rule in ['max','slope','orthogonal']:
  for name in tests:
   a=stats['combined_uni0',rule,name]
   for model in ['combined','combined_history_0','combined_decay']:
    d=a-stats[model,rule,name]
    comp.append([h,rule,name,model,len(d),d.mean(),*ci(d),sum(d>0)])
pd.DataFrame(sensitivity,columns='seconds model rule scenario lo hi affected_segments min_add max_add min_bg max_bg'.split()).to_csv(D/'sensitivity.csv',index=False,float_format='%.9f')
p=pd.DataFrame(rows,columns='seconds model rule scenario threshold background disturbed added removed auc'.split())
assert np.allclose(p.select_dtypes('number'),pd.read_csv(D/'shape.csv').select_dtypes('number'),atol=1e-8)
