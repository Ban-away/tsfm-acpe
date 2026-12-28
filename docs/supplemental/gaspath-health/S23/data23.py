from base22 import tb,raw,channels,meanby,Path,np,pd,sys,hashlib,fcntl
D=Path('reports/s23_codex'); R=Path('runs/s23_codex')
def atomic(path,**values):
 tmp=path.with_suffix('.partial.npz');np.savez(tmp,**values);tmp.replace(path)
def lock(k):
 fd=(R/(k+'.lock')).open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return fd
def write(name,rows,cols):
 df=pd.DataFrame(rows,columns=cols.split())
 assert df.notna().all().all(),name
 df.to_csv(D/(name+'.csv'),index=False,float_format='%.8f')
def full(x):
 y=x[:,:,-8:]
 return np.concatenate([x[:,:,1:7],x[:,:,7:9].mean(2,keepdims=True),x[:,:,9:11],y.mean(2,keepdims=True),np.sort(y,axis=2)[:,:,1:-1].mean(2,keepdims=True),y],2)
def contfeat(w):
 z=channels(w)[:,:,:3]
 a=np.concatenate([z,w[:,:,[0,1,6]]],2)
 d=a[:,:64].reshape(len(a),8,8,6).mean(2)
 e=d[:,:-1]-d[:,-1:]
 b=d[:,-1];gap=d[:,-1,3]-d[:,-1,4]
 return np.column_stack([e.reshape(len(a),-1),gap,b[:,4:],(d[:,7,2]-d[:,6,2])*b[:,4]/4000])
def period(t):
 return np.searchsorted(np.array(['2023','2024'],dtype='datetime64[s]').astype(int),t,side='right')
def take(t,ok,h):
 keep=[];last=-np.inf
 for j in np.flatnonzero(ok):
  if t[j]-last>=h+64:keep.append(j);last=t[j]
 return np.array(keep,dtype=int)
def arrays():
 return dict(np.load(R/'events.npz'))
def select(a,h,broad=False):
 return take(a['t'],a['ok'+str(h)] if broad else a['main'+str(h)],h)
def build():
 guard=lock('build')
 assert (R/'seconds.ok').exists()
 paths=sorted((R/'monthly').glob('??????.npy'))
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 tm=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 runs=m.segment.to_numpy();usable=m.usable.to_numpy()
 assert np.all(np.diff(tm)>0)
 def load(i):return np.load(paths[i],mmap_mode='r')
 rows=[];holds=[];parts=[];last=-np.inf
 for i in range(len(paths)):
  x0=load(i);before=load(i-1)[-320:] if i else x0[:0];after=load(i+1)[:320] if i+1<len(paths) else x0[:0]
  x=np.concatenate([before,x0,after])
  lo=len(before);hi=lo+len(x0)
  t=x[:,0].astype(int);assert (np.diff(t)>0).all()
  u=np.searchsorted(tm,t//60).clip(0,len(m)-1);match=tm[u]==t//60
  allowed=match&usable[u];g=runs[u]
  valid=allowed&np.isfinite(x).all(1)&(x[:,2]>=1200)&(x[:,5]>=10000)&(x[:,10]>=7000)
  cuts=np.r_[True,(np.diff(t)!=1)|(np.diff(g)!=0)|~valid[:-1]|~valid[1:]]
  b=np.flatnonzero(cuts&valid)
  end=np.flatnonzero(np.r_[cuts[1:],True]&valid)+1
  assert len(b)==len(end)
  cmd=x[:,1];chg=np.r_[True,np.abs(np.diff(cmd))>1]
  cs=np.flatnonzero((chg|cuts)&valid)
  pos=np.flatnonzero(chg&valid);pos=pos[(pos>=max(lo,64))&(pos<min(hi,len(x)-32))]
  ind=np.searchsorted(b,pos,side='right')-1
  pos=pos[(pos-b[ind]>=64)&(end[ind]-pos>=32)]
  jj=pos[:,None]+np.arange(-64,32)
  ca=cmd[jj];step=ca[:,67]-ca[:,63]
  gap=abs(ca[:,56:64]-x[jj[:,56:64],2]).mean(1)
  good=(np.ptp(ca[:,60:64],1)<.1)&(abs(step)>=60)&(abs(step)<=600)&(gap<=100)&(abs(ca[:,67]-ca[:,66])<.1)
  sel=pos[good]
  if len(sel):
   j=sel[:,None]+np.arange(-64,161)
   ok96=(end[np.searchsorted(b,sel,side='right')-1]-sel>=96)
   w=full(x[j.clip(0,len(t)-1)])
   w[~ok96,96:]=0
   c=w[:,:,0]
   stable=(np.ptp(c[:,32:64],1)<.1)&(np.ptp(c[:,66:96],1)<.1)
   ok32=np.ones(len(sel),bool)
   main96=stable&ok96&(abs(c[:,96:160]-c[:,67:68]).max(1)<=1)
   parts.append(dict(t=t[sel],w=w[:,:160],g=g[sel],ok32=ok32,ok96=ok96,main32=stable,main96=main96))
  # All intact constant-command stretches. Do not start a hold using a future step's time.
  anchors=[]
  for start,stop in zip(b[end-b>=160],end[end-b>=160]):
   edges=cs[np.searchsorted(cs,start):np.searchsorted(cs,stop)]
   if len(edges)>500:
    ends=np.r_[edges[1:],stop];wide=ends-edges>=128
    intervals=zip(edges[wide],ends[wide])
   else: intervals=zip(edges,np.r_[edges[1:],stop])
   for l,r in intervals:
    k=max(l+32,start+64)
    if k+96>r:continue
    for p in range(k,r-95,160):
     if lo<=p<hi and t[p]-last>=160:
      anchors.append(p);last=t[p]
  nh=0
  for ix in range(0,len(anchors),2048):
   v=np.array(anchors[ix:ix+2048])
   xx=x[v[:,None]+np.arange(-64,96)]
   ok=(np.ptp(xx[:,32:,1],1)<=1)&(abs(xx[:,56:64,1]-xx[:,56:64,2]).mean(1)<=100)
   if ok.any():
    v=v[ok];ww=full(xx[ok]);yy=ww[:,64:,9].reshape(len(v),6,16).mean(2)-ww[:,56:64,9].mean(1)[:,None]
    holds.append(dict(t=t[v],g=g[v],X=contfeat(ww),y=yy,prior=np.ptp(ww[:,:64,0],1)>1,steady=abs(ww[:,64:,0]-ww[:,64:,1]).mean(1)<=100))
    nh+=len(v)
  mid=slice(lo,hi)
  rows.append([len(x0),match[mid].sum(),allowed[mid].sum(),valid[mid].sum(),len(sel),nh])
  print('chunk',i+1,rows[-1])
 def pack(a):
  d={k:np.concatenate([q[k] for q in a]) for k in a[0]}
  d['f']=period(d['t']);assert (np.diff(d['t'])>0).all()
  return d
 a=pack(parts);b=pack(holds);assert min(np.diff(b['t']))>=160
 for h in (32,96):
  for broad in (False,True):
   ix=select(a,h,broad);print(h,broad,len(ix),np.bincount(a['f'][ix]))
 g=np.r_[a['g'],b['g']];f=np.r_[a['f'],b['f']]
 assert len(set(g))==sum(len(set(g[f==i])) for i in range(3))
 assert sum(q[0] for q in rows)==int((R/'seconds.ok').read_text())
 write('coverage',[np.sum(rows,0)],'seconds minute_match usable_minute usable_second step_candidates holds')
 counts=[]
 for h in (32,96):
  for label,idx in [('main',select(a,h)),('stream',select(a,h,True)),('hold',np.arange(len(b['t'])))]:
   s=b if label=='hold' else a
   for fold in range(3):
    ii=idx[s['f'][idx]==fold];t=s['t'][ii];z=s['g'][ii]
    prior=b['prior'][ii] if s is b else np.ptp(s['w'][ii,:64,0],1)>1
    rev=0 if s is b else np.sum((s['w'][ii,63,0]-s['w'][ii,0,0])*(s['w'][ii,67,0]-s['w'][ii,63,0])<0)
    counts.append([h,label,fold,len(t),len(set(z)),sum(prior),rev,np.isin(t,tb.time.values.astype('datetime64[s]').astype(int)).sum(),sum(~np.isin(z,tb.seg.values)),len(set(z)-set(tb.seg.values))])
 write('support',counts,'seconds cohort fold events segments prior opposite old_starts new_segment_events new_segments')
 atomic(R/'holds.npz',**b);atomic(R/'events.npz',**a)
 print('COMPLETE',len(a['t']),len(b['t']))
if __name__=='__main__':build()
