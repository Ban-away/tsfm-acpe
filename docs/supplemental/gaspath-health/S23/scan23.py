import sys,http.client,os,re
sec,minute,db=[os.environ[k] for k in ("SEC_SOURCE","MIN_SOURCE","DB_SOURCE")]
assert all(re.fullmatch(r"[a-zA-Z0-9_]+",s) for s in (sec,minute,db))
usr,pwd=sys.stdin.read().strip().splitlines()
def query(sql):
 c=http.client.HTTPConnection('127.0.0.1',8123,timeout=140)
 c.request('POST',f'/?database={db}&readonly=1&max_threads=2&max_execution_time=120&max_memory_usage=800000000&max_block_size=8192',body=sql.encode(),headers={'X-ClickHouse-User':usr,'X-ClickHouse-Key':pwd})
 resp=c.getresponse()
 data=resp.read()
 assert resp.status==200,(resp.status,data[:180])
 c.close()
 return data
from pathlib import Path
import numpy as np,pandas as pd,os,json,fcntl
root=Path("runs/s23_codex/monthly")
cols=json.load(open("runs/sec_v4/earlier.json"))["cols"]
assert len(cols)==18 and cols[-1]=='P229'
table=sec
if '--detach' in sys.argv:
 if os.fork():sys.exit(0)
 os.setsid()
 with open(os.devnull) as src,open("logs/s23_codex/scan.log","a") as dst:
  for fd in [0,1,2]:os.dup2((dst if fd else src).fileno(),fd)
guard=(root.parent/'scan.lock').open("a")
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
def counts():
 return dict(tuple(map(int,i.split())) for i in query(f"SELECT toYYYYMM(timestamp),count() FROM {table} GROUP BY 1 ORDER BY 1").decode().splitlines())
m=counts()
q=pd.read_pickle('runs/sec_v4/minmask.pkl')
assert q.index.is_unique and q.index.is_monotonic_increasing
u=np.frombuffer(query(f"SELECT toUnixTimestamp64Milli(timestamp) FROM {minute} ORDER BY timestamp FORMAT RowBinary"),'<i8')
assert np.array_equal(u+28800000,q.index.to_numpy(dtype='datetime64[ms]').astype('int64'))
print('minute matched',len(q),'months',len(m),'seconds',sum(m.values()))
for k,n in m.items():
 out=root/(str(k)+'.npy')
 if out.exists():
  assert np.load(out,mmap_mode='r').shape==(n,19)
  continue
 st=pd.Timestamp(str(k)+'01');en=st+pd.offsets.MonthBegin()
 sql="SELECT toFloat64(toUnixTimestamp64Milli(timestamp) / 1000 + 28800),"+','.join('ifNull(toFloat64('+x+'_mean),nan)' for x in cols)+f" FROM {table} WHERE timestamp>='{st}' AND timestamp<'{en}' FORMAT RowBinary"
 z=np.frombuffer(query(sql),'<f8').reshape(-1,19)
 assert len(z)==n
 if (np.diff(z[:,0])<0).any():z=z[np.argsort(z[:,0])]
 assert (np.diff(z[:,0])>=1).all() and (z[:,0]%1==0).all()
 np.save(out.with_suffix('.partial.npy'),z)
 out.with_suffix('.partial.npy').replace(out)
 print('part',len(list(root.glob('??????.npy'))),len(m),n)
 del z
assert counts()==m
(root.parent/'seconds.ok').write_text(str(sum(m.values())))
print('COMPLETE',sum(m.values()))
