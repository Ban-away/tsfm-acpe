from common5 import *
D=Path('reports/s7_subsystem')
V=np.load("runs/s7_dsh/d_revised_scores.npz")
te=V['valid']&(first>=np.load(O/'selected.npz')['cuts'][2])
j=I[te]
segments=np.split(j,np.where((np.diff(tm[j])!=5)|(np.diff(s[j])!=0))[0]+1)
idx=np.stack([seg[:18] for seg in segments if len(seg)>=18])
tbl=pd.read_csv(D/'compare.csv')
P=pd.read_csv(D/'probe_limit.csv').query("model=='lag'")
th=float(V['threshold'][0])
def confirm(A):
 z=np.zeros_like(A,dtype=bool)
 for sign in (-1,1):
  ok=A*sign>1
  z[:,2:]|=ok[:,:-2]&ok[:,1:-1]&ok[:,2:]
 f=z.any(-1);e=f.copy()
 for t in range(1,7):e[:,t:] &= ~f[:,:-t]
 return e[:,5:],z[:,5:]
def compare(raw,old,lv):
 center=raw-raw.mean(-1,keepdims=True)
 dc=center-(old-old.mean(-1,keepdims=True))
 norm=(dc-P['median'].values)/P.threshold_deg.values
 z=np.concatenate((lv/th,norm),axis=2)
 return (*confirm(z),z[:,5:])
# Rebuild the eight absolute readings before injecting a shift in a single measurement.
def probes(i):return y[i,:1]+y[i,3:]
temp=probes(q[idx]);temp30=probes(q[idx]-30)
lv=np.stack([V['level_z'][idx],V['delta_z'][idx]],-1).astype(float)
base=compare(temp,temp30,lv)[0].any(1)
assert base.sum()==20
res=[]
for magnitude in [2,4,-2,-4]:
 identified=[]
 for p in range(8):
  now=temp.copy();old=temp30.copy()
  now[:,5:,p]+=magnitude;old[:,11:,p]+=magnitude
  Z=lv.copy();Z[:,5:,0]+=magnitude/8/2.52906815277043
  Z[:,5,1]+=magnitude/8/.46166749132438634
  changes,moment,z=compare(now,old,Z)
  a=np.flatnonzero(changes.any(1)&~base)
  h=changes[a].argmax(1);m=moment[a,h,2:]
  correct=(m.sum(1)==1)&m[:,p]&(z[a,h,p+2]*magnitude>0)
  row=tbl.query("model=='lag' and tier=='all' and pattern=='step' and degrees==@magnitude and probe==@p+1").iloc[0]
  assert correct.sum()==row.correct_new and len(a)==row.added
  v=np.zeros(len(idx));v[a[correct]]=1
  identified.append(v)
 v=np.mean(identified,axis=0);u=by(v,s[idx[:,0]])
 res.append([magnitude,len(idx),len(u),v.mean(),u.mean(),*ci(u)])
out=pd.DataFrame(res,columns='step trials segments point_rate equal_run lo hi'.split())
out.to_csv(D/'checked.csv',index=False,float_format='%.8f')
print(out)
