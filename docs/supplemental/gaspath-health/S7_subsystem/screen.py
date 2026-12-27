from common5 import *
D=Path("reports/s7_subsystem")
scores=np.load("runs/s7_dsh/d_revised_scores.npz")
cuts=np.load(O/"selected.npz")["cuts"]
ref=np.load(O/"match1.npz")["ref"][:,0]
ok=ref>=0
cal=(first>=cuts[1])&(last<cuts[2])&ok
te=(first>=cuts[2])&ok
assert np.array_equal(ok,scores["valid"])
assert (cal.sum(),te.sum())==(35018,90825)
mask=pd.read_pickle('runs/sec_v4/minmask.pkl')
assert np.all(mask.segment.values[q-30]==s)
assert np.all((mask.index.asi8[q]-mask.index.asi8[q-30])==30*60*10**9)
Y=y[q]
a=Y[:,3:]-Y[ref,3:]
b=Y[:,3:]-y[q-30,3:]
def robust(v):
 m=np.median(v[cal],0)
 scale=np.median(abs(v[cal]-m),0)*1.4826
 assert (scale>0).all()
 return m,scale
def most(d):
 p=abs(d).argmax(-1)
 return np.take_along_axis(d,p[...,None],-1)[...,0],p
pars=[robust(most(a)[0]),robust(a),robust(b)]
levels=np.column_stack([scores['level_z'],scores['delta_z']]).astype(float)
sl=np.array([2.52906815277043,.46166749132438634])
raw0=np.column_stack([levels,scores['loc_z']])
def groups(ms):
 j=I[ms]
 return np.split(j,np.where((np.diff(tm[j])!=5)|(np.diff(s[j])!=0))[0]+1)
def trip(z):
 p=np.minimum(np.minimum(z[...,:-2,:],z[...,1:-1,:]),z[...,2:,:])
 n=np.maximum(np.maximum(z[...,:-2,:],z[...,1:-1,:]),z[...,2:,:])
 out=np.zeros_like(z)
 out[...,2:,:]=np.maximum(0,p)-np.maximum(0,-n)
 return out
def make(mode,lv,local):
 if mode=='S7':
  m,sd=pars[0];value,p=most(local)
  z=np.concatenate((lv,((value-m)/sd)[...,None]),-1)
  best=abs(z).argmax(-1)
  v=np.take_along_axis(z,best[...,None],-1)
  ch=np.where(best==2,p+2,best)
  z=(np.arange(10)==ch[...,None])*v
  return z
 m,sd=pars[1 if mode=='cross' else 2]
 v=(local-m)/sd
 return np.concatenate((lv if mode!='local' else np.zeros_like(lv),v),-1)
def onset(f):
 hist=np.pad(f,[(0,0)]*(f.ndim-1)+[(6,0)])
 return f & ~np.lib.stride_tricks.sliding_window_view(hist,7,axis=-1)[...,:6].any(-1)
modes=['S7','cross','lag','local']
bg=[];controls=[];thresholds={}
trial=np.array([h[:18] for h in groups(te) if len(h)>=18])
assert trial.shape==(280,18)
print('blocks, runs',len(trial),len(set(s[trial[:,0]])))
for mode in modes:
 use_lag=mode in ('lag','local')
 loc=b if use_lag else a
 z=make(mode,levels,loc)
 for stage,ms in [('cal',cal),('late',te)]:
  j=I[ms]
  v=trip(z[j])
  cont=(np.diff(tm[j])==5)&(np.diff(s[j])==0)
  v[2:][~(cont[1:]&cont[:-1])]=0
  if stage=='cal':
   u=np.sort(abs(v).max(-1))
   thresholds[mode]=float(scores['threshold'][0]) if mode=='S7' else .5*(u[-565]+u[-566])
  thr=thresholds[mode]
  f=(abs(v)>thr)
  k=f.any(-1)
  ids=np.where(k)[0];g=np.r_[0,np.cumsum(~cont)]
  count=np.sum(np.r_[True,(np.diff(tm[j[ids]])>30)|(np.diff(g[ids])!=0)])
  bg.append([mode,stage,len(j),thr,k.sum(),count,count*1200/len(j),*f[:,:2].sum(0),f[:,2:].any(1).sum()])
  if mode=='S7':assert (int(k.sum()),int(count))==((565,85) if stage=='cal' else (12274,576))
 z0=trip(z[trial]);e0=onset((abs(z0)>thr).any(-1))[:,5:].any(1)
 assert mode!='S7' or e0.sum()==19
 for pattern,amps in [('step',[2,-2,4,-4]),('ramp',[4,-4]),('common',[2])]:
  for amp in amps:
   def off(mins):
    return amp*(np.clip(mins/60,0,1) if pattern=='ramp' else (mins>=0))
   t=(np.arange(18)-5)*5
   add=off(t)
   dadd=add-off(t[:,None]-np.arange(1,6)).mean(1)
   common=pattern=='common'
   shifted=levels[trial]+np.column_stack([add,dadd])/sl/(1 if common else 8)
   for probe in ([-1] if common else range(8)):
    shape=np.zeros(8) if common else (np.arange(8)==probe).astype(float)-.125
    change=add-off(t-30) if use_lag else add
    h=loc[trial]+change[:,None]*shape
    hits=trip(make(mode,shifted,h))
    events=onset((abs(hits)>thr).any(-1))[:,5:]
    e=events.any(1)
    more=e&~e0
    on=5+events.argmax(1)
    right=(hits[np.arange(len(on)),on,probe+2]*np.sign(amp)>thr) if not common else hits[np.arange(len(on)),on,0]>thr
    good=right&more
    controls.append([mode,pattern,amp,probe+1,len(e),e0.sum(),e.sum(),more.sum(),(e0&~e).sum(),good.sum(),np.median((on[good]-5)*5) if good.any() else np.nan])
bg=pd.DataFrame(bg,columns='model stage n threshold ticks events events_per100h level_ticks delta_ticks local_ticks'.split())
ctrl=pd.DataFrame(controls,columns='model pattern degrees probe trials bg after added removed correct_new delay'.split())
print(bg.round(3).to_string(index=False))
assert len(ctrl)==196
assert ctrl.query("model=='S7' and pattern=='step' and degrees==4 and probe==1").iloc[0].added==13
assert ctrl.query("model=='S7' and pattern=='common'").iloc[0].added==19
for k,tbl in [('replay',ctrl),('background',bg)]:
 tbl.to_csv(D/(k+'.csv'),index=False,float_format='%.8f')
print(ctrl.groupby(['model','pattern','degrees'])[['added','removed','correct_new']].mean().round(1).to_string())
