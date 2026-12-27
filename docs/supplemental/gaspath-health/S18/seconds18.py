from base18 import *
import http.client,json
cols=[6,155,90,94,66,262,60,86,487,140,263,279,220,221,222,223,224,227,228,229]
def fetch(j):
 file=R/'seconds_minute.npz'
 if file.exists():
  with np.load(file) as h:
   assert np.array_equal(h['cols'],cols) and np.array_equal(h['id'],j)
   return h['v']
 import re
 table=os.environ['GAS_SECONDS_TABLE']
 if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*',table):raise ValueError('table')
 user,pwd=sys.stdin.read().strip().splitlines()
 source=Path(os.environ['A']);fields=json.loads((source/'fields.json').read_text())
 times=np.sort(np.memmap(source/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(fields))[:,0])
 start=int(times[j[0]]);end=int(times[j[-1]])+60
 assert end-start==len(j)*60 and end-start<48*3600
 sql='SELECT toFloat64(intDiv(toUnixTimestamp(timestamp),60)),toFloat64(count()),toFloat64(uniqExact(timestamp)),'+','.join(['ifNull(avg(P%d_mean),nan),toFloat64(count(P%d_mean))'%(k,k) for k in cols])+" FROM "+table+" WHERE timestamp>=toDateTime(%d) AND timestamp<toDateTime(%d) GROUP BY 1 ORDER BY 1 SETTINGS max_threads=2,max_execution_time=60 FORMAT RowBinary"%(start,end)
 c=http.client.HTTPConnection('127.0.0.1',8123,timeout=70)
 c.request('POST','/',body=sql,headers={'X-ClickHouse-User':user,'X-ClickHouse-Key':pwd})
 resp=c.getresponse();data=resp.read();c.close()
 if resp.status!=200:raise RuntimeError('Query returned HTTP '+str(resp.status))
 # Cast missing aggregates to NaN to preserve the fixed-width format.
 raw=np.frombuffer(data,dtype='<f8').reshape(-1,3+len(cols)*2)
 assert len(raw) and (np.diff(raw[:,0])>0).all()
 loc=np.searchsorted(times[j]//60,raw[:,0])
 assert np.array_equal(times[j[loc]]//60,raw[:,0])
 v=np.full((len(j),raw.shape[1]-1),np.nan);v[loc]=raw[:,1:]
 dump(file,id=j,cols=cols,v=v)
 return v
def run():
 lock=guard('second')
 z=component(change('pre','robust'))[:,0];original=calibration(z[:,None],.005,1.5)[2]
 j=parts['early'];j=j[original[j]&(abs(z[j])>10)]
 assert len(j)==146 and np.all(np.diff(j)==1)
 ii=np.arange(q[j[0]-288]-55,q[j[-1]]+1)
 v=fetch(ii)
 print('minutes',len(ii),'covered',np.isfinite(v[:,0]).sum(),'60 distinct',np.sum((v[:,0]==60)&(v[:,1]==60)))
 good=(v[:,0]==60)&(v[:,1]==60)
 a=Path(os.environ['A']);fields=json.loads((a/'fields.json').read_text())
 dat=np.memmap(a/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(fields))
 idx=np.argsort(dat[:,0])[ii]
 rows=[]
 for col,k in enumerate(cols):
  m=good&(v[:,3+2*col]==60)
  u=v[:,2+2*col]
  base='P%d_mean'%k
  exists=base in fields
  ma=dat[idx,fields.index(base)] if exists else np.full(len(ii),np.nan)
  ref=q[j-288,None]-np.arange(0,60,5)-ii[0];cur=ref+1440
  paired=(m[ref]&m[cur]).all(1)
  diff=(u[cur]-u[ref]).mean(1)[paired]
  rows.append([k,len(ii),np.isfinite(v[:,0]).sum(),good.sum(),m.sum(),int(exists),np.nanmedian(abs(ma[m]-u[m])) if exists and m.any() else None,len(diff),np.median(diff) if len(diff) else None,np.mean(diff<0) if len(diff) else None])
 df=pd.DataFrame(rows,columns='channel minutes present full unique_measured has_minute median_abs_discrepancy complete_pairs median_delta fraction_negative'.split())
 df.to_csv(D/'seconds.csv',index=False,float_format='%.8f')
 print('COMPLETE')
if __name__=='__main__':run()
