from data10 import tb,v4,np,pd,Path,atomic,hashlib,fcntl,sys,os
import json,subprocess
R=Path('runs/s12_codex');D=Path('reports/s12_codex')
def lock(tag):
 z=(R/(tag+'.lock')).open('a');fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB);return z
def prepare():
 guard=lock('source')
 if (R/'panel.npz').exists():return
 m=pd.read_pickle(v4/'minmask.pkl')
 ex=set(tb.seg)
 for f in ['runs/sec_v2/events.csv','runs/sec_v3/external_minutes.csv','runs/sec_v3/confirm_minutes.csv','runs/sec_v4/earlier.csv']:
  ex.update(pd.read_csv(f).segment)
 for _,z in pd.read_csv('reports/minute_v2/ramp_events.csv',parse_dates=['start','end']).iterrows():
  ex.update(m.loc[z.start-pd.Timedelta('8min'):z.end+pd.Timedelta('16min'),'segment'])
 b=m[m.usable&~m.segment.isin(ex)].sort_index()
 ranges=[]
 for g,a in b.groupby('segment'):
  t=a.index
  assert t.is_unique
  # Center up to four disjoint five-minute intervals per run.
  chunks=np.split(np.arange(len(t)),np.flatnonzero(np.diff(t)!=np.timedelta64(1,'m'))+1)
  chunk=max(chunks,key=len)
  n=min(4,len(chunk)//5)
  if not n:continue
  for k in range(n):
   j=chunk[int((k+.5)*len(chunk)/n)-2]
   ranges.append((t[j],t[j]+pd.Timedelta('5min'),g))
 ranges.sort()
 assert all(b[0]>=a[1] for a,b in zip(ranges,ranges[1:]))
 cols=json.load(open(v4/'earlier.json'))['cols']
 assert len(cols)==18
 import re
 assert all(re.fullmatch('P[0-9]+',k) for k in cols)
 panel=[];times=[];groups=[]
 # Source table passed by environment, never embedded in exported reports.
 table=os.environ['SEC_TABLE']
 assert re.fullmatch(r'[A-Za-z0-9_]+\.[A-Za-z0-9_]+',table)
 for j in range(0,len(ranges),60):
  sub=ranges[j:j+60]
  desc=str(sub)+str(cols)
  file=R/('part_'+hashlib.sha256(desc.encode()).hexdigest()[:16]+'.npz')
  if not file.exists():
   where=' OR '.join(f"(timestamp>='{a}' AND timestamp<'{b}')" for a,b,g in sub)
   q='SELECT toFloat64(toUnixTimestamp64Milli(timestamp)),'+','.join(['ifNull(toFloat64('+s+'_mean),nan)' for s in cols])+' FROM '+table+' WHERE '+where+' FORMAT RowBinary'
   cmd=['docker','exec',os.environ['DB_CONTAINER'],'clickhouse-client','--readonly=1','--max_threads=1','--max_memory_usage=300000000','--max_execution_time=90','--query',q]
   p=subprocess.run(cmd,capture_output=True,timeout=110)
   assert p.returncode==0,(p.returncode,p.stderr[:150])
   buf=np.frombuffer(p.stdout,dtype='<f8').reshape(-1,19)
   assert len(buf)<=300*len(sub)
   atomic(file,buf=buf)
  buf=np.load(file)['buf']
  ix=pd.to_datetime(buf[:,0].astype('int64'),unit='ms')+pd.Timedelta(hours=8)
  assert ix.is_unique
  z=pd.DataFrame(buf[:,1:],index=ix)
  for a,b,g in sub:
   u=z.reindex(pd.date_range(a,periods=300,freq='s')).values[22:278]
   if not np.isfinite(u).all() or u[:,1].min()<1200 or u[:,4].min()<10000 or u[:,9].min()<7000:continue
   panel.append(u);times.append(a);groups.append(g)
  print('processed',j+len(sub),'retained',len(panel))
 t=np.array(times,dtype='datetime64[s]');g=np.array(groups);w=np.stack(panel)
 assert (np.diff(t)>=np.timedelta64(300,'s')).all()
 assert not set(g)&ex
 runs=pd.unique(g);n=len(runs);assert n>=45
 fold=np.array([0 if i<int(.6*n) else 1 if i<int(.8*n) else 2 for i in pd.Index(runs).get_indexer(g)])
 assert (np.diff(fold)>=0).all()
 print('eligible',len(ranges),len(set(k[2] for k in ranges)),len(w),n)
 support=[]
 for i in range(3):
  b=fold==i
  support.append([i,sum(b),len(set(g[b])),sum(np.ptp(w[b,:,0],axis=1)>=60),sum((np.ptp(w[b,:,10:],axis=1)==0).any(1)),sum(abs(w[b,:,6]-w[b,:,7]).max(1)>2)])
 print(support)
 pd.DataFrame(support,columns='fold windows runs command60 frozen_probe inlet_gap2'.split()).to_csv(D/'support.csv',index=False)
 atomic(R/'panel.npz',w=w,t=t,g=g,fold=fold)
if __name__=='__main__':prepare()
