"""Source-key audits only. No later gas-path scores or pressure for rejected candidates."""
from coverage import R,D,np,json,inputs,key,wall
def validate(query,table,columns,sel):
    c,where=inputs(table,columns)
    # Locate the two adjacent speeds using high/low seconds independently via 15-second bins.
    s=query(f"""SELECT intDiv({key},15) AS j,countIf({c[0]}>7000),countIf({c[0]}<=7000)
          FROM {table} WHERE {where} GROUP BY j ORDER BY j""")
    hit={k for k,n,m in s if n>0}
    bins={k for k,n,m in s if m>0 and (k in hit or k-1 in hit)}
    cells=','.join(map(str,sorted({t for k in bins for t in range(k-4,k+9)})))
    series=query(f"""SELECT {key} AS clock,{','.join(c[:3])},toUnixTimestamp64Milli(timestamp)%1000
          FROM {table} WHERE {where} AND intDiv({key},15) IN ({cells}) ORDER BY timestamp""")
    t=np.array([r[0] for r in series],int)
    x=np.array([r[1:4] for r in series],float)
    valid=np.isfinite(x).all(1)&(np.array([r[4] for r in series])==0)
    unique,count=np.unique(t,return_counts=True)
    repeated=unique[count>1]
    valid &= ~np.isin(t,repeated)
    mask=(x[1:,0]<=7000)&(x[:-1,0]>7000)&(np.diff(t)==1)
    pos=np.flatnonzero(mask)+1
    T=t[pos]
    cuts=[];info=[];fuels=[]
    for i,m in zip(pos,T):
        window=np.searchsorted(t,np.arange(m-60,m+121))
        if max(window)>=len(t) or np.any(np.diff(window)!=1) or not valid[window].all() or t[window[0]]!=m-60 or t[window[-1]]!=m+120:continue
        z=x[window,:]
        assert z[:60,0].max()>9000 and z[60:,0].min()<1000
        n=z[:,0];stop=next(i for i in range(60,181) if n[i]<=4000)
        def at(k,v):return k-(v-n[k])/(n[k-1]-n[k])
        duration=at(stop,4000)-at(60,7000)
        assert duration>=3 and max(np.diff(z[59:stop+1,0]))<=100
        b=np.abs(z[59:stop+1,1:])
        fuel=z[59:stop+1,1]
        fuels.append([fuel.min(),fuel.max(),fuel[0],fuel[-1]])
        cuts.append([duration,b[:,0].max(),b[:,1].max()])
        info.append([np.any(b[:,0]>100),np.any(b[:,1]>200),np.any(z[59:stop+1,1]<0)])
    b=np.array(cuts);ok=np.array(info)
    sealed=np.load(R/'eligibility.npz')['stages']
    assert np.array_equal([len(pos),len(b),len(b),len(b),int((~ok[:,:2].any(1)).sum()),0],sealed)
    # Directly replay three key intervals for the first and last window of every segment.
    a=np.load('runs/s46_codex/episodes.npz')
    g=a['g'][a['p']==0]
    sub=np.unique(np.array([np.flatnonzero(g==j)[[0,-1]] for j in np.unique(g)]))
    sample=np.load(R/'sample.npz')
    ix=sample['t'][sub];cols=','.join(i+'_mean' for i in sel)
    spans=','.join(str(j//1800) for j in ix)
    raw=query(f"""SELECT {key} AS clock,{cols} FROM {table} WHERE {where}
        AND intDiv({key},1800) IN ({spans}) AND ({key})%1800>=1000 ORDER BY timestamp""")
    arr=np.asarray(raw,float).reshape(len(ix),800,14)
    assert np.array_equal(arr[:,:,0],ix[:,None]+np.arange(800))
    h=np.stack([arr[:,:8,1:].mean(1),arr[:,312:320,1:].mean(1)],axis=1)
    ret=arr[:,320:,5].reshape(len(ix),30,16).mean(2)
    err=max(np.max(abs(h-sample['h'][sub,:,:13])),np.max(abs(ret-sample['ret'][sub])))
    assert err<1.e-7
    status=dict(crossings=len(pos),continuous=len(b),fuel_exceeds=int(ok[:,0].sum()),
      power_exceeds=int(ok[:,1].sum()),both_exceed=int(ok[:,:2].all(1).sum()),any_negative_fuel=int(ok[:,2].sum()),
      median_deceleration_s=float(np.median(b[:,0])),cross_checked=int(len(ix)),max_gap=float(err))
    F=np.asarray(fuels)
    status.update(exceeds_positive=int((F[:,1]>100).sum()),exceeds_negative=int((F[:,0]<-100).sum()),
          first_exceeds=int((abs(F[:,2])>100).sum()),last_exceeds=int((abs(F[:,3])>100).sum()))
    print(status)
    (D/'field_check.json').write_text(json.dumps(status,indent=2)+'\n')
