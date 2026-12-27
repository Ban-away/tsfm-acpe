from base16 import *
import json
def run():
 lock16=guard('physics')
 a=Path(os.environ['A']);fields=json.loads((a/'fields.json').read_text())
 raw=np.memmap(a/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(fields))
 idx=np.argsort(raw[:,0])
 def col(k):return raw[idx,fields.index(k)]
 vals=np.stack([col('P%d_mean'%k) for k in (220,221,222,223,224,227,228,229)],1)
 dev=col('P279_mean')-vals.mean(1)
 count=col('P279_count')
 assert np.allclose(vals[q],y[q,:1]+y[q,3:]) and np.all(abs(dev[q])<=1)
 assert (count[q]>=1000).all() and (count[q]==aux[q,-1]).all()
 assert np.array_equal(pd.read_pickle('runs/sec_v4/minmask.pkl').usable.values[q],np.ones(n,bool))
 rows=[];branches=[];noise=[]
 b=hourly('pre');r=hourly('none')
 for period,j in [('cal',jc),('late',jt)]:
  large=[]
  for k,signal in [('pre',b),('none',r)]:
   z=center(signal[j]-signal[j-288])[:,1:]
   order=np.argsort(abs(z),axis=1)
   top=np.abs(z).max(1);m=top>4;large.append(m)
   for label,mask in [('large',m),('other',~m)]:
    ii=j[mask];dp=abs(x[q[ii],1]-x[q[ii-288],1])
    rr=signal[ii[:,None]-np.arange(288,-1,-12)]
    local=center(np.diff(rr,axis=1))[:,:,1:]
    peak=abs(np.take_along_axis(local,order[mask,None,-1:],2)[:,:,0]).max(1)
    span=np.ptp(x[q[ii[:,None]-np.arange(289)],1],axis=1)
    rows.append([k,period,label,len(ii),len(set(s[ii])),len(ii)/len(j),np.median(top[mask]),np.median(dp),(dp<50).mean(),(span<100).mean(),np.median(span),np.median(peak),(peak>2).mean(),((abs(z[mask])>2).sum(1)>=2).mean(),np.median(abs(dev[q[ii]])),np.mean(count[q[ii]]<2000),np.median(abs(y[q[ii],1]-y[q[ii-288],1])),np.median(abs(y[q[ii],2]-y[q[ii-288],2]))])
   for c in range(8):
    u=m&(order[:,-1]==c);ii=j[u];N=len(ii)
    branches.append([k,period,c+1,N,N/m.sum(),len(set(s[ii])),(abs(x[q[ii],1]-x[q[ii-288],1])<50).sum(),np.sum(abs(z[:,c])>4)])
  for name,mask in [('all',np.ones(len(j),bool)),('quiet',np.ptp(x[q[j[:,None]-np.arange(289)],1],axis=1)<100)]:
   ii=j[mask]
   with np.load(R/'none.npz') as u,np.load(R/'pre.npz') as v:
    pos=np.searchsorted(u['idx'],ii)
    assert np.array_equal(u['idx'][pos],ii) and np.array_equal(u['idx'],v['idx'])
    ra=u['bg24'][pos,2];rb=v['bg24'][pos,2]
    noise.append([period,name,len(ii),len(set(s[ii])),np.median(ra),np.median(rb),np.mean(rb>ra),np.mean(large[0][mask]&large[1][mask]),np.mean(large[0][mask]&~large[1][mask]),np.mean(~large[0][mask]&large[1][mask])])
 save('mechanism',rows,'model period group points runs share median_peak abs_power_change below50 whole_span_below100 median_span max_hourly_median jump_above2 cochange aggregate_gap low_count speed_change pressure_change')
 save('dominance',branches,'model period probe largest share runs below50 any_above4')
 save('noise',noise,'period group points runs direct_rms corrected_rms corrected_larger both_large corrected_only direct_only')
 print('COMPLETE')
if __name__=='__main__':run()
