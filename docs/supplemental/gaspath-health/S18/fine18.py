from base18 import *
import http.client,json
def point():
 with np.load(R/'seconds_minute.npz') as f:v=f['v'];cols=f['cols'].tolist();idx=f['id']
 def c(k):return v[:,2+2*cols.index(k)]
 def diff(k,h):
  rv=np.nanmedian(np.lib.stride_tricks.sliding_window_view(c(k),h),axis=-1)
  return rv[h:]-rv[:-h]
 h=5
 i=np.nanargmin(np.where(abs(diff(155,h))<50,diff(279,h),np.nan))+h
 rows=[]
 for h in [1,5,15,30,60]:
  m=v[i-h:i+h]
  rows.append([h,len(m),np.sum(m[:,0]<60),np.sum(m[:,1]!=m[:,0]),np.sum(m[:,3+2*cols.index(140)]<60),*[diff(k,h)[i-h] for k in [6,155,90,262,60,86,487,140,263,279]]])
 save('windows',rows,'side_minutes total_minutes incomplete duplicate_minutes valve_incomplete command power inlet speed pressure_mpa supply vane valve output_speed temp')
 return idx[i],cols
def fetch(j,cols):
 file=R/'focused_seconds.npz'
 if file.exists():
  with np.load(file) as h:
   assert np.array_equal(h['cols'],cols) and h['anchor']==j
   return h['v']
 import re
 table=os.environ['GAS_SECONDS_TABLE']
 if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*',table):raise ValueError('table')
 user,pwd=sys.stdin.read().strip().splitlines()
 source=Path(os.environ['A']);fields=json.loads((source/'fields.json').read_text())
 times=np.sort(np.memmap(source/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(fields))[:,0])
 start=int(times[j])-600;end=start+1200
 sql='SELECT toFloat64(toUnixTimestamp64Milli(timestamp)),'+','.join(['ifNull(P%d_mean,nan)'%k for k in cols])+" FROM "+table+" WHERE timestamp>=toDateTime(%d) AND timestamp<toDateTime(%d) ORDER BY timestamp SETTINGS max_threads=2,max_execution_time=30 FORMAT RowBinary"%(start,end)
 c=http.client.HTTPConnection('127.0.0.1',8123,timeout=40)
 c.request('POST','/',body=sql,headers={'X-ClickHouse-User':user,'X-ClickHouse-Key':pwd})
 resp=c.getresponse();data=resp.read();c.close()
 if resp.status!=200:raise RuntimeError('Query returned HTTP '+str(resp.status))
 raw=np.frombuffer(data,dtype='<f8').reshape(-1,1+len(cols))
 assert len(raw) and (np.diff(raw[:,0])>0).all()
 loc=(raw[:,0]/1000-start).astype(int);assert np.array_equal(loc*1000+start*1000,raw[:,0])
 v=np.full((1200,len(cols)),np.nan);v[loc]=raw[:,1:]
 dump(file,anchor=j,cols=cols,v=v)
 return v
def run():
 lock=guard('focused')
 j,cols=point();v=fetch(j,cols)
 print('complete',np.sum(np.isfinite(v).all(1)))
 # Initial outer baseline contains a setpoint change. Keep that diagnostic local.
 D=R
 rows=[];cross=[]
 for k in cols:
  u=v[:,cols.index(k)]
  for h in [3,5,10]:
   # The two-minute end plates are 5-7 minutes from the aggregate transition.
   a=u[180:300];b=u[900:1020]
   m=np.nanmedian(a);d=np.nanmedian(b)-m
   noise=max(1e-8,1.4826*np.nanmedian(abs(a-m)),1.4826*np.nanmedian(abs(b-m-d)))
   z=np.nanmean(np.lib.stride_tricks.sliding_window_view(u,h),axis=1)
   ok=(abs(d)>3*noise) and np.isfinite(u[180:1020]).all()
   ts=[]
   for level in [.1,.5,.9]:
    hit=np.sign(d)*(z-m)>=abs(d)*level
    idx=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(hit,10).all(-1))
    idx=idx[(idx+h-1>=300)&(idx+h-1<1020)]
    ts.append(int(idx[0]+h-1-600) if ok and len(idx) else None)
   if h==5:rows.append([k,np.isfinite(u).sum(),d,noise,abs(d)/noise,int(ok),np.nanmax(u[300:900])-np.nanmin(u[300:900])])
   cross.append([k,h,*ts])
 pd.DataFrame(rows,columns='channel finite delta noise ratio resolved central_range'.split()).to_csv(D/'change.csv',index=False,float_format='%.9f')
 pd.DataFrame(cross,columns='channel smooth_seconds t10 t50 t90'.split()).to_csv(D/'timing.csv',index=False,float_format='%.0f')
 print('COMPLETE')
if __name__=='__main__':run()
