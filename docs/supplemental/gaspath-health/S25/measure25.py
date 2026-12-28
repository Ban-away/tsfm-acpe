"""Read supplementary minute signals. Keep point values only in protected workspace."""
import numpy as np,pandas as pd,os,sys,http.client,re,fcntl
from pathlib import Path
out=Path('runs/s25_codex')
cols=[47,60,155,157,162,208,209,262,263,270,279,475,476,477,478,479,480,486,487]
fields=['P'+str(i) for i in cols]
def main():
 lock=open(out/'minute.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 t=os.environ['MIN_SOURCE'];db=os.environ['DB_SOURCE']
 assert all(re.fullmatch('[a-zA-Z0-9_]+',i) for i in [t,db])
 user,secret=sys.stdin.read().strip().splitlines()
 loc=out/'minute.npy'
 if not loc.exists():
  conn=http.client.HTTPConnection('127.0.0.1',8123,timeout=110)
  sql='SELECT toFloat64(toUnixTimestamp64Milli(timestamp)/1000+28800),'+','.join('ifNull(toFloat64('+s+'_mean),nan)' for s in fields)+' FROM '+t+' ORDER BY timestamp FORMAT RowBinary'
  conn.request('POST','/?database='+db+'&readonly=1&max_threads=2&max_execution_time=100&max_memory_usage=1500000000',body=sql.encode(),headers={'X-ClickHouse-User':user,'X-ClickHouse-Key':secret})
  res=conn.getresponse();data=res.read();assert res.status==200,(res.status,data[:180])
  v=np.frombuffer(data,'<f8').reshape(-1,len(fields)+1)
  conn.close()
  m=pd.read_pickle('runs/sec_v4/minmask.pkl')
  assert np.array_equal(v[:,0],m.index.to_numpy(dtype='datetime64[s]').astype(int))
  tmp=loc.with_suffix('.partial.npy');np.save(tmp,v);tmp.replace(loc)
 else:v=np.load(loc,mmap_mode='r')
 d=pd.DataFrame(v[:,1:],columns=fields);valid=(d.P155>=1200)&(d.P262>=10000)
 print(len(v),valid.sum())
 for col in fields:
  x=d.loc[valid,col].dropna()
  if len(x):print(col,len(x),*np.round(np.quantile(x,[.05,.5,.95]),4))
  else:print(col,0)
if __name__=='__main__':main()
