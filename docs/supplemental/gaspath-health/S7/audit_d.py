from common5 import *
R=Path("runs/s7_dsh");D=Path("reports/s7_codex");E=Path("reports/s7_dsh")
Z=np.load(R/'d_revised_scores.npz')
sel=np.load(O/'selected.npz')
ref=np.load(O/'match1.npz')['ref'][:,0];cuts=sel['cuts'];valid=ref>=0
cal=(first>=cuts[1])&(last<cuts[2])&valid; te=(first>=cuts[2])&valid
assert np.array_equal(valid,Z['valid'])
a=sel['a'][sel['mode']==1];r=ref[a]
def short(a,r):
 p=x[q[a]];t=x[q[r]]
 X=[(p[:,1:]-t[:,1:])/[40,.5,.35],(p[:,0]-t[:,0])/40,(p[:,1:]-[3800,28,100])/[1200,12,1],(p[:,0]-p[:,1])/40]
 for K in (1,5):
  def dif(z):
   raw=x[q[z,None]-np.arange(1,K+1)]-x[q[z],None]
   return np.clip(raw/[100,100,1,.15],-10,10).mean(1)
  g,h=dif(a),dif(r)
  X.extend([g-h,abs(g)-abs(h)])
 return np.column_stack(X)

t=last[a]<cuts[1]
X=short(a[t],r[t]);T=y[q,0];Mu=X.mean(0);Sd=X.std(0);Sd[Sd<1e-9]=1
X=(X-Mu)/Sd
Y=T[a[t]]-T[r[t]]
coef=np.linalg.solve(X.T@X+.01*np.eye(24),X.T@(Y-Y.mean()))
idx=I[valid]
L=T-T[ref]-Y.mean()
L[idx]-=((short(idx,ref[idx])-Mu)/Sd)@coef
dt=T-y[q[:,None]-np.arange(1,6),0].mean(1)
d=dt-dt[ref];local=y[q,3:]-y[q[ref],3:]
def features(l,d,local):
 p=np.argmax(abs(local),axis=-1)
 return np.stack((l,d,np.take_along_axis(local,p[...,None],axis=-1)[...,0]),axis=-1),p
x0,p0=features(L,d,local)
mu=np.median(x0[cal],0);scale=np.median(abs(x0[cal]-mu),axis=0)*1.4826
ZZ=(x0-mu)/scale
assert np.allclose(ZZ[valid],np.stack([Z[k+'_z'] for k in ('level','delta','loc')],axis=-1)[valid],atol=2e-6)
thr=np.quantile(abs(ZZ[cal]).max(1),.95); assert abs(thr-Z['threshold'][0])<1e-7
def keys(z,p):
 j=abs(z).argmax(-1)
 y=np.take_along_axis(z,j[...,None],axis=-1)[...,0]
 return np.where(abs(y)>thr,2*np.where(j<2,j,p+2)+(y>0),-1)
def flags(k):
 H=k[...,None]==np.arange(20)
 def vote(m,w,t):
  a=np.zeros_like(m)
  if m.shape[-2]<w:return a
  a[...,w-1:,:]=np.lib.stride_tricks.sliding_window_view(m,w,axis=-2).sum(-1)>=t
  return a
 A=vote(H,3,3)
 return [a.any(-1) for a in [A,vote(H,5,4),vote(A,5,4)]]
def groups(m):
 j=I[m]
 return np.split(j,np.where((np.diff(tm[j])!=5)|(np.diff(s[j])!=0))[0]+1)
def onsets(a):
 return a & (np.lib.stride_tricks.sliding_window_view(np.pad(a,[(0,0),(6,0)]),7,axis=1)[:,:,:6].sum(-1)==0)
K=keys(ZZ,p0)
BG=pd.read_csv(E/'D_background.csv')
for phase,ms in [('calibration',cal),('terminal',te)]:
 g=groups(ms)
 pts=np.zeros(3);events=np.zeros(3)
 for h in g:
  if len(h)<3:continue
  for i,A in enumerate(flags(K[h])):
   pts[i]+=A.sum();events[i]+=onsets(A[None])[0].sum()
 B=BG[BG.period==phase]
 assert np.array_equal(pts,B.n_trigger_points) and np.array_equal(events,B.n_events)
 print(phase,events,pts)
C=pd.read_csv(E/'D_controlled.csv')
stats=[]
for prefix in [5,12]:
 w=np.stack([b[:prefix+13] for b in groups(te) if len(b)>=prefix+13])
 clean=(K[w[:,:prefix]]<0).all(1)
 bg=flags(K[w])
 for name,group in C.groupby('scenario',sort=False):
  local1=local[w].copy()
  dur=int(name.split('_')[-1].replace('min',''))//5 if 'pulse' in name else 13
  h=slice(prefix,prefix+dur)
  if 'single' in name:
   local1[:,h]-=.5;local1[:,h,0]+=4
  delta=np.zeros(w.shape);delta[:,h]=.5 if 'single' in name else 2
  A,P=features(L[w]+delta,d[w]+np.diff(delta,axis=1,prepend=0),local1)
  kk=keys((A-mu)/scale,P)
  inject=flags(kk)
  stop=prefix+min(dur+7,13)
  for i,(_,g) in enumerate(group.iterrows()):
   bg_hit=onsets(bg[i])[:,prefix:stop]
   inj_hit=onsets(inject[i])[:,prefix:stop]
   if prefix==5:
    assert inj_hit.sum()==g.injected_event_count and bg_hit.sum()==g.background_event_count,(name,i)
    assert abs(inj_hit.any(1).mean()-g.injected_response_rate)<1e-8
   for mask,tier in [(np.ones(len(w),bool),'all'),(clean,'clear')]:
    yes=inj_hit[mask].any(1);before=bg_hit[mask].any(1)
    more=yes&~before
    delay=inj_hit[mask][more].argmax(1)*5
    stats.append([prefix,tier,name,g.rule,mask.sum(),len(set(s[w[mask,0]])),before.sum(),yes.sum(),more.sum(),sum(before&~yes),float(yes.mean()-before.mean()),np.median(delay) if len(delay) else np.nan])
out=pd.DataFrame(stats,columns='prefix tier case rule blocks runs background controlled added lost net_rate delay_added_min'.split())
out.to_csv(D/'event_audit.csv',index=False,float_format='%.8f')
print(out.query('prefix==12 and tier=="clear"').to_string(index=False))
