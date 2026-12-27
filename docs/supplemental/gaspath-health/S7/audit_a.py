from common5 import *
D=Path("reports/s7_codex")
m=pd.read_pickle('runs/sec_v4/minmask.pkl')
assert (m.index.values.astype("datetime64[m]").astype(int)[q]==tm).all()
sel=np.load(O/"selected.npz")
P=np.load("runs/s7_dsh/a_pairs.npz")
a,b,c=[P[k] for k in ['common','same','nearest']]
u=sel['a'][sel['mode']==0]
v=np.load(O/'match1.npz')['ref']
assert np.array_equal(a,u[v[u,0]>=0])
assert np.array_equal(b,np.load(O/'match0.npz')['ref'][a,0])
assert np.array_equal(c,v[a,0])
assert (tm[b]+64<=tm[a]).all() and (s[b]==s[a]).all() and (last[c]<first[a]).all()
assert (tag[b]==0).all() and (tag[c]==0).all()
X=x[q,1:]/[40,.5,.35]
def dist(i,j):return np.linalg.norm(X[i]-X[j],axis=-1)
d=dist(a,b); gap=tm[a]-tm[b]
j=v[a]; lag=tm[a,None]-tm[j]
dd=abs(dist(a[:,None],j)-d[:,None])
valid=(j>=0)&(lag<=1440)&(lag<=2*gap[:,None])&(dd<=.15)
assert (valid.any(1)==P['has_time']).all() and (P['has_time'].sum()==7)
assert np.all(np.where(valid.any(1),j[np.arange(len(a)),np.argmin(np.where(valid,dd,np.inf),axis=1)],-1)==P['time_comparable'])
Y=y[q]
diff=abs(Y[a,:3]-Y[c,:3])-abs(Y[a,:3]-Y[b,:3])
v1=by(diff,s[a]).mean(0)
t=pd.read_csv('reports/s7_dsh/A_results.csv')
assert np.allclose(v1,t.query('model=="raw" and cohort=="nearest_d"').segment_equal_diff.values[:3])
# All stable earlier endpoints within a day, independently of top-10 truncation.
L=[]
for i in a[tm[a]-first[a]<1440]:
 ids=np.arange(tm.searchsorted(tm[i]-1440),tm.searchsorted(tm[i]-64,side='right'))
 r=ids[tag[ids]==0];r=r[dist(i,r)<=1]
 sc=r[s[r]==s[i]];cc=r[last[r]<first[i]]
 if not len(cc) or not len(sc):continue
 ds=dist(i,sc);dc=dist(i,cc)
 da=tm[i]-tm[sc];db=tm[i]-tm[cc]
 h=np.abs(ds[:,None]-dc)
 w=(h<=.15)&(db<=2*da[:,None])
 if not w.any():L.append([i,-1,-1]);continue
 ii,jj=np.where(w)
 z=np.lexsort((db[jj]-da[ii],h[ii,jj]))[0]
 L.append([i,sc[ii[z]],cc[jj[z]]])
L=np.array(L)
print("within_day",len(L),"eligible",sum(L[:,1]>=0))
# Identify interruption evidence in raw intervening data, independent of quality filter.
def counts(mask):return np.cumsum(np.asarray(mask).astype(int))
miss=counts(np.r_[False,np.diff(m.index.asi8)!=60*10**9])
off=counts((x[:,1]<100)&(y[:,1]<500))
low=counts(x[:,1]<=1000)
def cause(i,r):
 l=q[r];h=q[i]
 return np.select([off[h]-off[l]>=5,miss[h]>miss[l],low[h]>low[l]],['low_speed_power','time_gap','low_power'],'filter_only')
uq,lo=np.unique(s,return_index=True)
st=lo[1:];en=st-1
res=[]
for name,i,r in [('adjacent',st,en),('common',a,c),('day',L[L[:,1]>=0,0],L[L[:,1]>=0,2])]:
 group=cause(i,r)
 for typ in np.unique(group):
  k=group==typ
  res.append([name,typ,k.sum(),len(set(s[i[k]])),np.median(tm[i[k]]-tm[r[k]])])
A=pd.DataFrame(res,columns='set gap_group n segments median_minutes'.split())
A.to_csv(D/'gap.csv',index=False);print(A)
res=[]
def report(key,i,j,k):
 if not len(i):return
 e=Y[i]-Y[j];f=Y[i]-Y[k]
 def errors(h):return np.column_stack([abs(h[:,:3]),np.sqrt((h[:,3:]**2).mean(1))])
 d=by(errors(f)-errors(e),s[i])
 for t,field in enumerate(['temp','shaft','press','local']):
  res.append([key,field,len(i),len(d),len(set(k)),np.median(tm[i]-tm[j]),np.median(tm[i]-tm[k]),d[:,t].mean(),*ci(d[:,t])])
report('filtered',*L[L[:,1]>=0].T)
report('prior',a,b,c)
for l,h in [(0,1440),(1440,10080),(10080,43200),(43200,129600),(129600,525600),(525600,1e9)]:
 k=((tm[a]-tm[c])>l)&((tm[a]-tm[c])<=h)
 report('gap_gt_'+str(l),a[k],b[k],c[k])
r=pd.DataFrame(res,columns='set field n segments references median_same median_cross effect lo hi'.split())
r.to_csv(D/'age.csv',index=False,float_format='%.8f')
print(r.query('field=="temp"').round(3).to_string(index=False))
# out-of-range of control variables
i=sel['a'];j=sel['r'];g=(sel['mode']==0)&(sel['fold']==0)&(tag[i]==0)
f=np.column_stack([x[q,0]-x[q,1],trend,aux[q,2],aux[q,0],aux[q,1]])
lim=np.quantile(abs(f[i[g]]-f[j[g]]),.99,axis=0)
print("99th",lim)
pd.DataFrame(dict(feature=['tracking','trend','range','flow','vane'],same=(abs(f[a]-f[b])>lim).mean(0),cross=(abs(f[a]-f[c])>lim).mean(0))).to_csv(D/'support.csv',index=False,float_format='%.8f')
print((D/'support.csv').read_text())
