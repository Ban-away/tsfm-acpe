"""Small read-only ClickHouse queries from the protected host. No source identifiers in reports."""
from pathlib import Path
import numpy as np,pandas as pd,os,re,sys,json,requests,fcntl
D=Path('reports/s41_codex');R=Path('runs/s41_codex')
probes=[220,221,222,223,224,227,228,229]
fields=[6,7,12,13,42,43,44,45,46,47,48,60,61,64,65,66,67,77,81,82,83,84,85,86,87,90,94,95,140,143,154,155,156,157,159,160,162,163,166,196,201,202,*probes,262,263,270,276,277,279,446,475,476,478,479,480,481,482,483,484,487,494,495,500,503,513,514,515]
def query(cols,condition):
 src=os.environ['SOURCE41'];assert re.fullmatch(r'[A-Za-z0-9_]+[.][A-Za-z0-9_]+',src)
 user,pw=sys.stdin.read().splitlines()
 sql='SELECT toFloat64(toUnixTimestamp64Milli(timestamp)), '+','.join('ifNull(P%d_mean,nan)'%c for c in cols)+' FROM '+src+' '+condition+' ORDER BY timestamp FORMAT RowBinary'
 v=requests.post('http://127.0.0.1:8123',auth=(user,pw),params={'readonly':1,'max_threads':2,'max_execution_time':90},data=sql.encode(),timeout=110)
 if not v.ok:raise ValueError(v.status_code)
 a=np.frombuffer(v.content,dtype='<f8').reshape(-1,len(cols)+1)
 assert len(a)>0 and (np.diff(a[:,0])>0).all() and np.all(a[:,0]%1000==0)
 return a[:,0]/1000,a[:,1:]
def times():
 root=Path('runs/minute_v1');names=json.loads((root/'fields.json').read_text())
 return np.sort(np.memmap(root/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(names))[:,0])
def save(name,rows,h):
 a=pd.DataFrame(rows,columns=h.split());assert len(a)
 a.to_csv(D/(name+'.csv'),index=False,float_format='%.10g',na_rep='')
def main():
 lock=open(R/'focus.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 prev=np.load('runs/s18_codex/focused_seconds.npz')
 key=int(prev['anchor']);s=int(times()[key])
 file=R/'extra.npz'
 if not file.exists():
  t,v=query(fields,'WHERE timestamp>=toDateTime(%d) AND timestamp<toDateTime(%d)'%(s-600,s+600))
  assert np.array_equal(t,s+np.arange(-600,600))
  assert np.array_equal(v[:,[fields.index(j) for j in prev['cols']]],prev['v'],equal_nan=True)
  np.savez(file,cols=fields,v=v)
 f=np.load(file);assert list(f['cols'])==fields
 v=f['v'];assert np.array_equal(v[:,[fields.index(j) for j in prev['cols']]],prev['v'],equal_nan=True)
 T=v[:,[fields.index(j) for j in probes]];a=np.c_[v,T.mean(1),T.std(1),np.ptp(T,axis=1)]
 counts=[];rows=[]
 for k,x in zip([*fields,'mean8','std8','range8'],a.T):
  mask=np.isfinite(x);unique=len(np.unique(x[mask]))
  counts.append([k,sum(mask),unique,sum((x[1:]!=x[:-1])&mask[1:]&mask[:-1])])
  if unique<2:continue
  for start,end in [(60,180),(90,210),(120,240),(30,120)]:
   if not mask[600-end:600+end].all():continue
   l=x[600-end:600-start];r=x[600+start:600+end]
   base=np.median(l);d=np.median(r)-base
   noise=max(1e-9,*[1.4826*np.median(abs(z-np.median(z))) for z in [l,r]])
   strong=abs(d)>=3*noise
   z=np.convolve(x,np.ones(5)/5,'valid')
   hits=np.sign(d)*(z-base)>=abs(d)*.5
   j=np.flatnonzero(np.convolve(hits,np.ones(10),mode='valid')==10)+4-600
   j=j[(j>=-60)&(j<120)]
   rows.append([k,start,end,d,noise,int(strong),int(j[0]) if strong and len(j) else None,np.ptp(x[600-end:600+end])])
 save('available',counts,'channel valid levels changes')
 save('focus',rows,'channel inner outer delta noise clear half_s span')
if __name__=='__main__':main()
