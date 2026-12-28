from combine22 import *
from abrupt22 import local,pulse,calc,quantile,score,correction,vec
def main():
 guard=lock('last')
 vals=[];pairs=[];sensitivity=[];alarm=[];byprobe=[];checks=[]
 for h in (32,96):
  ids,w,z,y,g,f=get(h);k=h//16;tr=f==0;c=f==1;b=f==2
  a=dict(np.load(R/('all%d.npz'%h)));assert np.array_equal(a.pop('ids'),ids)
  X=features(w,z)
  names=['physics','multi_full0','multi_power0']
  for key in ['triple0','triple1','triple2','triple3','weak0','history0','speed0','patch0']:
   q=np.load(R/(key+'.npz'));ix=np.searchsorted(q['ids'],ids)
   assert np.array_equal(q['ids'][ix],ids)
   xp=q['values'][ix,:k].astype(float);assert np.isfinite(xp).all()
   extra,reg=stats(X,y,g,f,xp)
   a[key]=fork(extra,a['physics'],xp);names.append(key)
  data={}
  for key in names:
   err=meanby(losses(y[b],a[key][b]),g[b])
   data[key]=err;vals.append([h,key,*err.mean(0)])
   loc=meanby(abs((unpack(y)-unpack(a[key]))[b,:,3:]).mean(1),g[b])
   for j in range(8):byprobe.append([h,key,j+1,loc[:,j].mean()])
  for key,v in data.items():
   if key!='triple0':
    for j in [2,3,4]:pairs.append([h,key,groups[j],*ci(data['triple0'][:,j],v[:,j])])
  if h!=96:continue
  # Compute rolling contrasts once per perturbation, independent of model.
  loc=local(w);d0=pulse(loc)
  tests=[]
  for onset in [0,17,49]:
   for rise in (0,4,16,96-onset):
    v=np.arange(h)+.5-onset
    wave=(v>0).astype(float) if not rise else np.clip(v/rise,0,1)
    d=np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(4),wave],8)
    for cat in ['common','single','mixed']:
     for i in range(1 if cat=='common' else 8):
      sig=np.zeros(8)
      if cat!='single':sig+=2
      if cat!='common':sig[i]+=2
      target=np.r_[cat!='single',np.arange(8)==(i if cat!='common' else -1)]
      for sign in (-1,1):
       L=sign*pulse(loc[b]+sign*sig[:,None]*d[:,None,:])
       tests.append((onset,rise,cat,sign,wave.reshape(k,16).mean(1),target,sig,L.max(1),L.min(1)))
  for name in ['triple0','physics','multi_full0']:
   e=np.delete(unpack(y)-unpack(a[name]),2,axis=2)
   for cap in ([0.,.2,1.] if name=='triple0' else [.2]):
    P=correction(k,cap);a0=vec(P@e);mu=np.median(a0[tr],0);sd=np.maximum(1.4826*np.median(abs(a0[tr]-mu),axis=0),[.1,.01]+[.01]*9)
    q=score((a0-mu)/sd);sc=calc([q,d0])
    def threshold(u):
     ref=np.array([quantile(o,g[u],.90) for o in sc[u].T])
     return ref*quantile((sc[u]/ref).max(1),g[u],.95)
    cut=threshold(c);orig=(sc>cut).any(1)
    cuts=[threshold(c&(g!=i)) for i in np.unique(g[c])]
    bg=[meanby((sc[b]>lim).any(1),g[b]).mean() for lim in cuts]
    sensitivity.append([name,cap,meanby(orig[c],g[c]).mean(),meanby(orig[b],g[b]).mean(),min(bg),max(bg)])
    hits={}
    for onset,rise,cat,sign,wave,target,sig,hi,lo in tests:
     v=e[b].copy();v[:,:,2:]+=sign*wave[:,None]*sig[None,:]
     for j in reversed(range(1,k)):v[:,j]-=cap*v[:,:j].mean(1)
     q=sign*score((vec(v)-mu)/sd)[:,:,2]
     pos=np.column_stack([q.max(1)>cut[1],hi>cut[2]])
     neg=(q.min(1)<-cut[1])|(lo< -cut[2]).any(1)
     hits.setdefault((onset,rise,cat),[]).append((pos==target).all(1)&~neg&~orig[b])
    for key,v in hits.items():
     r=meanby(np.mean(v,0),g[b])
     alarm.append([name,cap,*key,r.mean()]);checks.append((name,cap,*key,r))
  old=pd.read_csv(D/'abrupt.csv')
  for name,cap,onset,rise,cat,v in checks:
   if name=='triple0':continue
   row=old[(old.model==name)&(old.local=='pulse')&(old.onset==onset)&(old.rise==rise)&(old.target==cat)]
   assert len(row)==1 and abs(row.exact.iloc[0]-v.mean())<1.e-7
 write('control_scores',vals,'seconds model shaft pressure mean local probe')
 write('control_pairs',pairs,'seconds baseline target segments better estimate reference delta low high')
 write('control_probes',byprobe,'seconds model probe mae')
 write('joint_bg',sensitivity,'model cap calibration late jackknife_low jackknife_high')
 write('joint_alert',alarm,'model cap onset rise target exact')
if __name__=='__main__':main()
