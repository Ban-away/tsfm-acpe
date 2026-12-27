from data10 import tb,v4,np,pd,Path,atomic,hashlib,fcntl,sys,os
import json,subprocess
R=Path('runs/s13_codex');D=Path('reports/s13_codex')
def lock(tag):
 z=(R/(tag+'.lock')).open('a');fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB);return z
def prepare():
 guard=lock('source')
 if (R/'confirm.npz').exists():return
 m=pd.read_pickle(v4/'minmask.pkl')
 import re
 table=os.environ['MIN_TABLE']
 assert re.fullmatch(r'[A-Za-z0-9_]+\.[A-Za-z0-9_]+',table)
 field=json.load(open(v4/'earlier.json'))['cols'][1]
 assert re.fullmatch('P[0-9]+',field)
 if not (R/'minute.npz').exists():
  q=f'SELECT toFloat64(toUnixTimestamp64Milli(timestamp)),ifNull(toFloat64({field}_mean),nan) FROM {table} FORMAT RowBinary'
  cmd=['docker','exec',os.environ['DB_CONTAINER'],'clickhouse-client','--readonly=1','--max_threads=1','--max_memory_usage=300000000','--max_execution_time=90','--query',q]
  p=subprocess.run(cmd,capture_output=True,timeout=110);assert p.returncode==0
  atomic(R/'minute.npz',buf=np.frombuffer(p.stdout,dtype='<f8').reshape(-1,2))
 a=np.load(R/'minute.npz')['buf'];ix=pd.to_datetime(a[:,0].astype('int64'),unit='ms')+pd.Timedelta(hours=8)
 assert ix.is_unique and m.index.is_unique
 x=pd.Series(a[:,1],index=ix).reindex(m.index)
 assert m.index.is_monotonic_increasing
 ok=m.usable&np.isfinite(x)&(m.index.year>=2024)
 old=np.load('runs/s12_codex/panel.npz')['t']
 avoid=np.sort(np.r_[tb.time.values.astype('datetime64[s]'),old,np.load(R/'panel.npz')['t']])
 delta=np.min(np.stack([abs(m.index.values.astype('datetime64[s]')-avoid[(avoid.searchsorted(m.index.values.astype('datetime64[s]'))+j).clip(0,len(avoid)-1)]) for j in [-1,0]]),0)
 ok &= delta>np.timedelta64(10,'m')
 for _,z in pd.read_csv('reports/minute_v2/ramp_events.csv',parse_dates=['start','end']).iterrows():
  ok.loc[z.start-pd.Timedelta('8min'):z.end+pd.Timedelta('16min')]=False
 valid=(ok.rolling(5).sum().shift(-4)==5)&(m.segment.shift(-4)==m.segment)&(m.index.to_series().shift(-4)-m.index.to_series()==pd.Timedelta('4min'))
 b=m[valid].copy()
 b['activity']=(x.shift(-1)-x).abs()[valid]
 rng=np.random.default_rng(731)
 ranges=[]
 for g,a in b.groupby('segment'):
  kept=[]
  for key in ['high','medium','low']:
   if key=='high':cand=a[a.activity>=60].index
   elif key=='medium':cand=a[(a.activity>=15)&(a.activity<60)].index
   else:cand=a[a.activity<15].index
   if len(cand):cand=cand[rng.permutation(len(cand))]
   n=0
   for v in cand:
    if all(abs(v-e)>=pd.Timedelta('6min') for e in kept):
     ranges.append((v,v+pd.Timedelta('5min'),g));kept.append(v);n+=1
     if n>=4:break
 ranges.sort()
 print('candidate windows',len(ranges),len(set(k[2] for k in ranges)))
 assert all(b[0]>=a[1] for a,b in zip(ranges,ranges[1:]))
 missing=np.zeros(3,int)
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
   if not pd.date_range(a+pd.Timedelta(seconds=22),periods=256,freq='s').isin(ix).all():missing[0]+=1;continue
   if not np.isfinite(u).all():missing[1]+=1;continue
   if u[:,1].min()<1200 or u[:,4].min()<10000 or u[:,9].min()<7000:missing[2]+=1;continue
   panel.append(u);times.append(a);groups.append(g)
  print('processed',j+len(sub),'retained',len(panel))
 t=np.array(times,dtype='datetime64[s]');g=np.array(groups);w=np.stack(panel)
 assert (np.diff(t)>=np.timedelta64(300,'s')).all()
 year=t.astype('datetime64[Y]').astype(int)+1970
 fold=(year>=2023).astype(int)+(year>=2024).astype(int)
 for j in range(3):
  assert not set(g[fold==j])&set(g[fold!=j])
 assert all(abs(t-q).min()>np.timedelta64(600,'s') for q in avoid)
 print('excluded gap invalid operating',missing)
 print('panel',[(sum(fold==i),len(set(g[fold==i]))) for i in range(3)])
 atomic(R/'confirm.npz',w=w,t=t,g=g,fold=fold,missing=missing)
if __name__=='__main__':prepare()
