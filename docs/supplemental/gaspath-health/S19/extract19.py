from common9 import *
import http.client,json,re
D=Path('reports/s19_codex');R=Path('runs/s19_codex')
cols=[6,155,262,60,90,94,66,86,487,263,220,221,222,223,224,227,228,229]
def plan():
 a=Path(os.environ['A']);fields=json.loads((a/'fields.json').read_text())
 times=np.sort(np.memmap(a/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(fields))[:,0]).astype('int64')
 assert np.array_equal(times[q]//60+480,tm)
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 seg=m.segment.values;ok=m.usable.values
 assert np.array_equal(seg[q],s)
 focus=seg[int(np.load('runs/s18_codex/focused_seconds.npz')['anchor'])]
 part=np.full(len(times),-1)
 for w,h in enumerate([fit,cal,te]):
  ix=np.isin(seg,np.unique(s[h]))&(seg!=focus)
  assert (part[ix]<0).all()
  part[ix]=w
 j=np.flatnonzero(abs(np.diff(x[:,0]))>=2)+1
 j=j[(j>=4)&(j<len(times)-6)]
 j=j[(seg[j-3]==seg[j+4])&(part[j]>=0)&(times[j+4]-times[j-3]==420)&ok[j[:,None]+np.arange(-3,5)].all(1)]
 # collect adjacent changes jointly
 groups=np.split(j,np.where(np.diff(j)>8)[0]+1)
 intervals=np.array([(times[g[0]-3],times[g[-1]+4]+60) for g in groups])
 print('candidate minutes, blocks, seconds',len(j),len(groups),np.diff(intervals).sum(),flush=True)
 return times,seg,part,intervals
def retrieve():
 f=(R/'fetch.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 t,g,p,intervals=plan()
 file=R/'seconds.npz'
 if file.exists():
  with np.load(file) as h:assert np.array_equal(h['cols'],cols) and np.array_equal(h['intervals'],intervals)
  print('cached');return
 table=os.environ['GAS_SECONDS_TABLE']
 if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*',table):raise ValueError('table')
 user,pwd=sys.stdin.read().strip().splitlines();chunks=[]
 for i in range(0,len(intervals),60):
  sub=intervals[i:i+60];fn=R/f'part{i}.npz'
  if not fn.exists():
   pred=' OR '.join('(timestamp>=toDateTime(%d) AND timestamp<toDateTime(%d))'%tuple(pair) for pair in sub)
   sql='SELECT toFloat64(toUnixTimestamp64Milli(timestamp)),'+','.join(['ifNull(toFloat64(P%d_mean),nan)'%k for k in cols])+' FROM '+table+' WHERE '+pred+' ORDER BY timestamp SETTINGS max_threads=2,max_execution_time=90 FORMAT RowBinary'
   c=http.client.HTTPConnection('127.0.0.1',8123,timeout=100)
   c.request('POST','/',body=sql,headers={'X-ClickHouse-User':user,'X-ClickHouse-Key':pwd})
   resp=c.getresponse();data=resp.read();c.close()
   if resp.status!=200:raise RuntimeError('Query returned HTTP '+str(resp.status))
   raw=np.frombuffer(data,dtype='<f8').reshape(-1,len(cols)+1)
   assert len(raw) and (np.diff(raw[:,0])>0).all() and (raw[:,0]%1000==0).all()
   dump(fn,cols=cols,sub=sub,raw=raw)
  with np.load(fn) as h:
   assert np.array_equal(h['sub'],sub) and np.array_equal(h['cols'],cols)
   chunks.append(h['raw'])
  if i%300==0:print('blocks processed',min(i+60,len(intervals)),flush=True)
 v=np.vstack(chunks);assert (np.diff(v[:,0])>0).all()
 dump(file,cols=cols,intervals=intervals,v=v[:,1:],tm=(v[:,0]//1000).astype('int64'))
 print('COMPLETE',len(v))
if __name__=='__main__':retrieve()
