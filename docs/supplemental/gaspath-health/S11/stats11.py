from data11 import *
rows=[];pairs=[];times=[]
def compute(kind,h,g,masks,t,y,ss,models,sub):
 tr,ca,te=masks
 filters=dict(all=te,separated=te&thin(t,h),cal=ca,**{k:te&v for k,v in sub.items()})
 for k,b in filters.items():
  values={}
  for name,p in models.items():
   e=meanby(abs(p[b]-y[b]),g[b])
   assert np.isfinite(e).all()
   values[name]=e.mean(1)
   rows.append([kind,h,k,name,b.sum(),len(e),e.mean(),np.median(values[name]),e[:,-1].mean()])
   if k=='all':
    for j,num in enumerate(ss):times.append([kind,h,name,num,e[:,j].mean()])
  if k=='cal':continue
  if kind=='step':refs=['strong_constant','S10_added','strong_ridge3','strong_decay_cal']
  else:refs=['constant','group0_cal','ridge3','decay_cal','uni0','mismatch','ridge64']
  for ref in refs:
   for name,v in values.items():
    if name==ref:continue
    delta=v-values[ref]
    low,high=np.quantile(np.random.default_rng(907).choice(delta,(5000,len(v))).mean(1),[.025,.975])
    pairs.append([kind,h,k,name,ref,len(v),sum(delta<0),delta.mean(),low,high])
for h in (32,96):
 src=np.load(R/'hold.npz');i=src['i'+str(h)]
 t=src['time'][i];g=src['run'][i];w=src['pre'][i];mask=split(t,g)
 f=np.load(R/f'control{h}.npz');ss=f['ss']
 y=src['y'+str(h)][:,ss,2]
 recent=np.ptp(w[:,:,0],1)
 models={k:f[k] for k in f.files if k!='ss'}
 compute('hold',h,g,mask,t,y,ss,models,dict(recent=recent>=60,flat=recent<=1))
 f=np.load(R/f'step{h}.npz')
 ids,X,Y,g,mask=view(h);assert np.array_equal(f['ids'],ids) and np.array_equal(f['ss'],ss)
 t=tb.time.values[ids];direction=tb.step.values[ids]
 models={k:f[k] for k in f.files if k not in ['ids','ss']}
 compute('step',h,g,mask,t,Y[:,ss,2],ss,models,dict(up=direction>0,down=direction<0))
for name,records,cols in [('scores',rows,'task h subset method windows runs mae median_run end_mae'),('paired',pairs,'task h subset method reference runs lower_mae delta low high'),('curve',times,'task h method second mae')]:
 z=pd.DataFrame(records,columns=cols.split())
 z.to_csv(D/(name+'.csv'),index=False,float_format='%.9f')
 if name=='scores':
  print(z[(z.subset=='all')&z.method.str.match('^(constant|mismatch|decay_cal|uni0|group0|group[123]$|ridge|strong_(constant|decay_cal|uni0|group0|ridge)|S10)')].round(5).to_string(index=False))
