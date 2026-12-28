from base24 import *
from monitor22 import vec,score,correction,quantile
def scale_power(p,f,g,e):
 n,k,m=e.shape;tr=f==0
 pre=p[:,:64];post=p[:,64:]
 assert len(post[0])==k*16
 level=np.abs(post-pre[:,-8:].mean(1,keepdims=True))
 dist=np.abs(np.diff(p[:,63:],axis=1))
 s=np.log1p(np.stack([np.broadcast_to(np.std(pre,1)[:,None]/20,(n,k)),np.maximum.accumulate(level,1)[:,15::16]/50,np.cumsum(dist,1)[:,15::16]/100],2))
 r=e[:,:,2:]
 med=np.median(r,2)
 y=np.log(np.stack([np.hypot(e[:,:,0]/10,e[:,:,1]),np.abs(med),np.mean(abs(r-med[:,:,None]),2)],2)+[.1,.03,.03])
 w=groupwt(g[tr]);rat=[]
 for j in range(k):
  q=s[tr,j];center=w@q
  z=(q-center)/np.sqrt(w@((q-center)**2)).clip(.1)
  coef=np.linalg.solve((z.T*w)@z+.1*np.eye(3),(z.T*w)@(y[tr,j]-w@y[tr,j]))
  val=(s[:,j]-center)/np.sqrt(w@((q-center)**2)).clip(.1)@coef
  rat.append(np.exp(val.clip(-np.log(2),np.log(2))))
 return np.stack(rat,1)
def transform(r):
 # Separate robust section temperature from eight zero-sum responses.
 return np.median(r,2,keepdims=True),r-r.mean(2,keepdims=True)
def bank(r,g,diagonal,local):
 n,k,d=r.shape;weights=groupwt(g)
 mu=np.median(r,0);x=(r-mu).reshape(n,-1)
 sd=(1.4826*np.median(abs(x),0)).clip(.025)
 u=np.clip(x/sd,-4,4);u-=weights@u
 C=(u.T*weights)@u
 if diagonal:C=np.diag(np.diag(C))
 C=(.75*C+.25*np.eye(k*d))*sd[:,None]*sd
 fields=np.eye(d)-np.ones((d,d))/d if local else np.eye(1)
 matrices=[]
 for j in range(2,k+1):
  a=j*d
  templates=[]
  for t in (np.ones(j),(np.arange(j)+.5)/j):
   templates.append(np.kron(t[:,None],fields))
  M=np.column_stack(templates)
  t=np.linalg.solve(C[:a,:a],M)
  t/=np.sqrt((M*t).sum(0))
  assert np.all(np.isfinite(t))
  matrices.append(np.pad(t,((0,k*d-a),(0,0))))
 return mu,np.column_stack(matrices)
def apply(r,par):
 u,W=par
 n,k,d=r.shape
 z=(r-u).reshape(n,-1)@W
 return z.reshape(n,(k-1)*2,d)
def peak(z):
 return np.stack([z.max(1),-z.min(1)],-1)
def calibration(peaks,g,c):
 magn=peaks.max(-1)
 refs=np.zeros(magn.shape[1])
 for s in [slice(0,2),slice(2,3),slice(3,11)]:
  refs[s]=quantile(magn[c,s].max(1),g[c],.90)
 assert (refs>0).all()
 limit=quantile((magn[c]/refs).max(1),g[c],.95)
 return refs*limit
def fit(e,p,g,f,kind,adaptive):
 tr=f==0;n,k,_=e.shape;P=correction(k,.2)
 sf=scale_power(p,f,g,e) if adaptive else np.ones((n,k,3))
 raw=vec(P@e)
 raw/=sf[:,:,[0,0,1]+[2]*8]
 mu=np.median(raw[tr],0);sd=np.maximum(1.4826*np.median(abs(raw[tr]-mu),axis=0),[.1,.01]+[.01]*9)
 mech=peak(score(((raw-mu)/sd)[:,:,:2]))
 common,local=transform(e[:,:,2:])
 if kind!='adjacent':
  ca=bank(common[tr]/sf[tr,:,1:2],g[tr],kind=='diag',False)
  la=bank(local[tr]/sf[tr,:,2:3],g[tr],kind=='diag',True)
 def test(ix,shift):
  if kind=='adjacent':
   z=vec(P@e[ix]+np.concatenate([np.zeros((k,2)),P@shift],1))
   z/=sf[ix][:,:,[0,0,1]+[2]*8]
   return peak(score((z-mu)/sd))
  c,l=transform(e[ix,:,2:]+shift)
  return np.concatenate([mech[ix],peak(apply(c/sf[ix,:,1:2],ca)),peak(apply(l/sf[ix,:,2:3],la))],1)
 bg=test(f>=0,np.zeros((k,8)))
 cuts=calibration(bg,g,f==1)
 return bg,cuts,test
def shiftcases(k,extra):
 for amp in ([1.,2.] if extra else [2.]):
  for kind in (['step','ramp','delayed','pulse'] if extra and amp==2 and k>2 else ['step','ramp']):
   onset=0 if kind!='delayed' else 32
   t=np.arange(16*k)+.5-onset
   wave=np.clip(t/(16*k-onset),0,1) if kind=='ramp' else ((t>0)&((t<=4) if kind=='pulse' else True)).astype(float)
   for cat in ['common','single']+(['mixed'] if extra and amp==2 and kind in ['step','ramp'] else []):
    yield kind,amp,cat,wave.reshape(k,16).mean(1)*amp
def run(label):
 guard=lock('signal'+label)
 d=dict(np.load(R/(label+'.npz')))
 y=d['y'];g=d['g'];p=d['p'];f=d['f'];k=y.shape[1];b=f==2;c=f==1
 bg=[];sim=[];pairs=[];profile=[];mem={};records={}
 for name in ['physics','triple','power']+(['forward','reverse'] if label.startswith('main') else []):
  e=np.delete(unpack(y)-unpack(d[name]),2,axis=2)
  for kind,adaptive in [('adjacent',False),('diag',False),('gls',False),('gls',True),('adjacent',True)]:
   if name not in ('physics','triple') and (kind=='diag' or adaptive):continue
   tag=kind+('_scale' if adaptive else '')
   peaks,cuts,test=fit(e,p,g,f,kind,adaptive)
   hit=(peaks>cuts[None,:,None]).any(2)
   clean=~hit[b].any(1)
   mem[name,tag,'bg']=meanby(~clean,g[b]);records[name+'_'+tag+'_bg']=~clean
   for group,j in [('cal',c),('late',b),('prior',b&d['prior']),('quiet',b&~d['prior'])]:
    if not j.any():continue
    bg.append([name,tag,group,j.sum(),len(set(g[j])),*meanby(np.stack([hit[j].any(1),hit[j,:2].any(1),hit[j,2],hit[j,3:].any(1)],1),g[j]).mean(0)])
   for shape,amp,cat,wave in shiftcases(k,name=='triple' and not label.startswith('actual')):
    targets=[];exact=[]
    for probe in range(8 if cat!='common' else 1):
     v=np.zeros(8);tgt=[]
     if cat!='single':v+=1;tgt.append(2)
     if cat!='common':v[probe]+=1;tgt.append(3+probe)
     for pol in [0,1]:
      shift=(1-2*pol)*wave[:,None]*v
      z=test(b,shift)>cuts[None,:,None]
      ok=z[:,tgt,pol].all(1)&clean
      targets.append(ok);exact.append(ok&(z.sum((1,2))==len(tgt)))
    rate=np.mean(exact,0)
    task=shape+'_'+cat+'_'+str(int(amp))
    q=meanby(rate,g[b]);mem[name,tag,task]=q
    sim.append([name,tag,shape,cat,amp,meanby(np.mean(targets,0),g[b]).mean(),q.mean()])
    if amp==2 and shape in ['step','ramp'] and cat!='mixed':
     records[name+'_'+tag+'_'+task]=rate
     if cat=='single':
      for j,val in enumerate(meanby(np.array(exact).reshape(8,2,-1).mean(1).T,g[b]).mean(0)):profile.append([name,tag,shape,j+1,val])
   print(label,name,tag,mem[name,tag,'bg'].mean())
 for (name,tag,key),x in mem.items():
  if name!='triple':continue
  for ref,t in [('triple','adjacent'),('triple','diag'),('triple','gls'),('physics',tag),('power',tag)]:
   if (name,tag)==(ref,t) or (ref,t,key) not in mem:continue
   pairs.append([tag,ref,t,key,*ci(x,mem[ref,t,key])])
 write(label+'_bg',bg,'model rule part events groups confirmation mechanical common local')
 write(label+'_sim',sim,'model rule shape family amplitude target exact')
 write(label+'_gain',pairs,'rule ref ref_rule target groups lower current reference difference low high')
 write(label+'_probe',profile,'model rule shape probe exact')
 atomic(R/(label+'_replay.npz'),g=g[b],**records)
 print('COMPLETE',label)
if __name__=='__main__':
 for label in sys.argv[1:]:run(label)
