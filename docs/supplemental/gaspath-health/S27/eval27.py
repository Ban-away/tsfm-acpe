from stress27 import evaluation,effects,scenarios,modes
from base27 import *
from alarm26 import normalize,quick,slow,two,levels
def get_scale(y):
 # Deleting one observation from the sum of squares around the sample mean.
 v=y-y.mean(-1,keepdims=True)
 u=(np.sum(v*v,-1,keepdims=True)-8*v*v/7).clip(0)/7
 return np.sqrt(.08**2+u)
def prepare():
 a,e=source();j,idx,c,b,q=evaluation()
 g=a['g'][idx];move=a['power'][idx]>=60
 assert np.array_equal(g,data()['grp'][j]) and b[q].all() and len(set(g[q]))==16
 s=np.load(O/'short.npz');L=np.load(O/'reference.npz')
 z=s['power'][idx]
 h=normalize(a,s['power'])[idx]
 u=slow(L['bounded']);pr=np.roll(u,1,axis=0)
 other=np.column_stack([quick(z/h)[:,:3],levels(two(u,pr))])
 methods={}
 wid=np.empty_like(e)
 for card in (0,1):
  for k,slot in ((2,0),(6,1)):
   wid[card::2,slot]=np.load(R/f'h{k}_{card}.npz')['width']
 methods['fixed']=np.ones_like(e[idx])
 methods['power']=np.broadcast_to(h[:,:,3:],e[idx].shape)
 methods['quantile']=.08+wid[idx]
 methods['peer']=get_scale(e[idx])
 methods['linear_peer']=get_scale(s['linear'][idx,:,3:])
 methods['hold_peer']=get_scale(s['hold'][idx,:,3:])
 checks=[]
 for m in modes:
  z=[]
  for seed in seeds:
   p=np.load(R/(m+str(seed)+'.npz'));z.append(p['scale'][idx])
   methods[m+str(seed)]=z[-1]
   checks.append([m,seed,int(p['params']),float(p['self_error'])])
  methods[m]=np.mean(z,0)
 write('train',checks,'mode seed trainable self_error')
 raw={k:s[k][idx,:,3:] for k in ['power','linear','hold']}
 return g,c,b,q,move,other,(u,pr),methods,raw,idx
def tag_of(name):
 return name.split('_')[0] if name in ['linear_peer','hold_peer'] else 'power'
def read_replay(mode,tag,ix):
 ans=[]
 for sd in (0,1):
  p=np.load(R/f'{mode}_{tag}_{sd}.npz')
  assert np.array_equal(ix[sd::2],p['src'])
  assert p['error']<2.e-4
  if sd==0:out=np.empty((len(p['scale']),16,len(ix),2,8),'f')
  out[:,:,sd::2]=p['scale']
 return out
def local_scores(r):
 return np.maximum(r.max(-2),-r.min(-2)).max(-1)
def quantile(x,g,q=.99):
 return percentile(x[:,None],g,q)[0]
def slices(b,q,move):
 return [('replay',q),('replay_move',q[move[q]]),('replay_small',q[~move[q]]),('late',np.flatnonzero(b)),('late_move',np.flatnonzero(b&move)),('late_small',np.flatnonzero(b&~move))]
def analyze():
 guard=lock('eval')
 g,c,b,q,move,other,pair,methods,raw,idx=prepare()
 mlist=['fixed','power','quantile','peer','linear_peer','hold_peer',*modes]
 groups=slices(b,q,move)
 bg=[];rep=[];audit=[];diff=[];score={};strata=[];tail=[];seedrows=[];sens=[];thresh=[]
 C=percentile(other[c],g[c]);nuisance=(other/C).max(1)
 for name,sc in methods.items():
  r=raw[tag_of(name)];pk=local_scores(r/sc)
  cut=quantile(pk[c],g[c])
  joint=np.maximum(nuisance,pk/cut)
  qj=quantile(joint[c],g[c])
  cfg={'single':(cut,pk>cut),'joint':(cut*qj,joint>qj)}
  for n in (1,3):
   v=quantile(pk[b],g[b],1-n/100)
   cfg['match'+str(n)]=(v,pk>v)
  sustain=abs(two((r/sc)[:,0],(r/sc)[:,1])).max(1)
  scut=quantile(sustain[c],g[c])
  cfg['persistent']=(scut,sustain>scut)
  if name in mlist:
   for label,(v,fire) in cfg.items():
    for key,sel in [('cal',c),('late',b),('late_move',b&move),('late_small',b&~move)]:
     a=by(fire[sel],g[sel]);start=fire&sel
     ep=start&(~np.roll(start,1)|(np.roll(g,1)!=g))
     bg.append([name,label,key,v,sum(sel),len(a),start.sum(),ep.sum(),a.mean(),fire[sel].mean(),sum(a>0)])
   for label,sel in [('cal_move',c&move),('late_move',b&move),('late_small',b&~move)]:
    tail.append([name,label,sum(sel),*np.quantile((sc[sel,1]*cut).ravel(),[.1,.5,.9]),np.median(abs(r[sel,1])),np.quantile(abs(r[sel,1]),.99)])
   for kg in np.unique(g[c]):
    m=c&(g!=kg);cx=quantile(pk[m],g[m])
    sens.append([name,cx,by(pk[b]>cx,g[b]).mean()])
   thresh.append([name,cut,qj,*(qj*C)])
  score[name]=cfg
 write('background',bg,'method rule stratum threshold points groups alerts episodes balanced pooled active')
 write('effective',tail,'method stratum points physical_p10 physical_p50 physical_p90 residual_p50 residual_p99')
 write('joint',thresh,'method local_scale multiplier speed pressure common level local_level')
 tmp=pd.DataFrame(sens,columns=['method','cut','rate'])
 write('sensitivity',[[nm,*v.cut.quantile([0,.5,1]),*v.rate.quantile([0,.5,1])] for nm,v in tmp.groupby('method')],'method cut_min cut_median cut_max rate_min rate_median rate_max')
 for tag,step in scenarios():
  main=tag=='ramp20'
  I=np.flatnonzero(b) if main else q
  effect=effects(step)
  tests={};sel_list=groups if main else groups[:3]
  for name in mlist:
   r=raw[tag_of(name)]
   current=r[I][None]+effect[:,None]
   base=methods[name]
   if name in ['inside','outside','small']:
    values=read_replay(name,tag,idx[I])
    scale=values.mean(0)
    if main:
     for k,sd in enumerate(seeds):
      nm=name+str(sd)
      checks=measure(current,values[k],I,score[nm],g,sel_list,main)
      for (label,sg),(_,obs) in checks.items():
       if label=='single' and sg in ['replay_move','late_move','replay']:
        fire=score[nm][label][1]
        seedrows.append([name,sd,sg,by(fire[b],g[b]).mean(),*obs.mean(0)])
   elif name.endswith('peer'):scale=get_scale(current)
   else:scale=np.broadcast_to(base[I],current.shape)
   err=max(abs(scale[k,:,:,k%8]-base[I,:,k%8]).max() for k in range(16))
   assert err<2e-4,(err,name)
   audit.append([tag,name,err])
   checks=measure(current,scale,I,score[name],g,sel_list,main)
   for (label,sg),(points,obs) in checks.items():
    tests[name,label,sg]=obs[:,2]
    rep.append([name,label,tag,sg,points,len(obs),*obs.mean(0),*interval(obs[:,2])])
  if main:
   for candidate,base in [('inside','power'),('inside','peer'),('inside','outside'),('inside','blind'),('inside','small'),('peer','power'),('peer','linear_peer'),('peer','hold_peer'),('small','peer')]:
    for label in ('single','joint','match1','match3','persistent'):
     for sg,_ in sel_list:
      d=tests[candidate,label,sg]-tests[base,label,sg]
      diff.append([candidate,base,label,sg,len(d),sum(d>1.e-10),d.mean(),*interval(d)])
  print('evaluated',tag)
 write('replay',rep,'method rule change stratum points groups clean direction unique low high')
 write('gain',diff,'method baseline rule stratum groups improved difference low high')
 write('seeds',seedrows,'method seed stratum background clean direction unique')
 write('invariance',audit,'change method max_difference')
 print('COMPLETE evaluation')
def measure(current,scale,I,cfg,g,sel_list,main):
 z=current/scale
 out={};sg=np.repeat([-1,1],8)
 for label,(cut,fire) in cfg.items():
  if not main and label not in ('single','joint'):continue
  if label=='persistent':
   u=two(z[:,:,0],z[:,:,1]);peak=abs(u)
   own=np.stack([a[:,i%8]*sg[i] for i,a in enumerate(u)])
  else:
   peak=abs(z).max(2)
   own=np.stack([(a[:,:,i%8]*sg[i]).max(1) for i,a in enumerate(z)])
  clean=~fire[I];ok=clean[None]&(own>cut)
  unique=ok&((peak>cut).sum(-1)==1)
  A=np.column_stack([clean,ok.mean(0),unique.mean(0)])
  for name,k in sel_list:
   pos=np.searchsorted(I,k);assert np.array_equal(I[pos],k)
   out[label,name]=(len(k),by(A[pos],g[k]))
 return out
if __name__=='__main__':analyze()
