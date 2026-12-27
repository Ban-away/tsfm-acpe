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
# Count merged events after same-direction confirmation.
def calc(v,g):
 hits=np.where(v)[0]
 if not len(hits):return 0
 return int(1+((np.diff(hits)>6)|(np.diff(g[hits])!=0)).sum())
def tune(z,j,g):
 glob=(abs(z[:,:2])>t0).any(1)
 loc=abs(z[:,2:]).max(1)
 best=-1
 for v in np.unique(loc)[::-1]:
  f=glob|(loc>v)
  ne=calc(f,g)
  if best<ne<=85:
   best=ne;th=v
  if ne==85:break
 return th
t0=float(scores['threshold'][0])
trial=np.stack([h[:18] for h in groups(te) if len(h)>=18])
pre=np.ones(len(trial),bool)
cfg={};bg=[];cuts_out=[]
for mode in ('S7','cross','lag'):
 loc=b if mode=='lag' else a
 z=make(mode,levels,loc)
 for stage,ms in [('cal',cal),('late',te)]:
  j=I[ms];v=trip(z[j])
  cont=(np.diff(tm[j])==5)&(np.diff(s[j])==0)
  v[2:][~(cont[1:]&cont[:-1])]=0
  g=np.r_[0,np.cumsum(~cont)]
  if stage=='cal':
   threshold=np.full(10,t0)
   if mode!='S7':
    threshold[2:]=tune(v,j,g)
    m,sd=pars[1 if mode=='cross' else 2]
    for k in range(8):cuts_out.append((mode,k+1,m[k],sd[k],threshold[2]*sd[k]))
  triggers=abs(v)>threshold;present=triggers.any(1)
  ne=calc(present,g)
  bg.append([mode,stage,len(j),len(set(s[j])),threshold[2],present.sum(),ne,ne*1200/len(j),*triggers[:,:2].sum(0),triggers[:,2:].any(1).sum()])
  if stage=='cal':assert ne<=85
 f0=(abs(trip(z[trial]))>threshold).any(-1)
 pre &= ~f0[:,:5].any(1)
 cfg[mode]=(threshold,loc,onset(f0)[:,5:].any(1))
ctrl=[]
for mode,(theta,loc,e0) in cfg.items():
 for scenario,amps in [('step',[2,-2,4,-4]),('ramp1h',[4,-4]),('ramp6h',[4,-4]),('ramp24h',[4,-4]),('common',[2,-2]),('prior',[4])]:
  for amp in amps:
   def off(t):
    if scenario=='prior':return np.full_like(t,float(amp))
    if scenario.startswith('ramp'):
     return amp*np.clip(t/(60*int(scenario[4:-1])),0,1)
    return amp*(t>=0)
   t=(np.arange(18)-5)*5
   add=off(t)
   dadd=add-off(t[:,None]-np.arange(1,6)).mean(1)
   common=scenario=='common'
   shifted=levels[trial]+np.column_stack([add,dadd])/sl/(1 if common else 8)
   for probe in ([-1] if common else range(8)):
    shape=np.zeros(8) if common else (np.arange(8)==probe).astype(float)-.125
    change=add-off(t-30) if mode=='lag' else add
    h=loc[trial]+change[:,None]*shape
    hits=trip(make(mode,shifted,h))
    f=(abs(hits)>theta)
    events=onset(f.any(-1))[:,5:]
    e=events.any(1)
    on=5+events.argmax(1)
    mat=hits[np.arange(len(on)),on]
    right=(mat[:,probe+2]*np.sign(amp)>theta[probe+2])&((abs(mat[:,2:])>theta[2:]).sum(1)==1) if not common else mat[:,0]*np.sign(amp)>theta[0]
    for tier,mask in [('all',np.ones(len(e),bool)),('clear',pre)]:
     more=e&~e0&mask
     good=right&more
     ctrl.append([mode,tier,scenario,amp,probe+1,mask.sum(),len(set(s[trial[mask,0]])),(mask&e0).sum(),(mask&e).sum(),more.sum(),(mask&e0&~e).sum(),good.sum(),np.median((on[good]-5)*5) if good.any() else np.nan])
bg=pd.DataFrame(bg,columns='model stage n runs local_threshold ticks events events_per100h level_ticks delta_ticks local_ticks'.split())
ctrl=pd.DataFrame(ctrl,columns='model tier pattern degrees probe trials runs bg after added removed correct_new delay'.split())
print(bg.round(3).to_string(index=False))
cuts_out=pd.DataFrame(cuts_out,columns='model probe median scale threshold_deg'.split())
print(cuts_out.groupby("model").threshold_deg.agg(['min','median','max']))
for k,tbl in [('compare',ctrl),('event_budget',bg),('probe_limit',cuts_out)]:
 tbl.to_csv(D/(k+'.csv'),index=False,float_format='%.8f')
print(ctrl.query("tier=='all' and degrees>0").groupby(['model','pattern','degrees'])[['bg','added','removed','correct_new','delay']].mean().round(1).to_string())
print(ctrl.query("tier=='clear' and model=='lag'").groupby(['pattern','degrees'])[['trials','bg','added','correct_new']].mean().round(1).to_string())