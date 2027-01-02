"""Eligibility only, locate unlabelled decelerations independently of pressure and turbine channel."""
import numpy as np,datetime as dt,hashlib,json,re
from pathlib import Path
D=Path('reports/balance01')
R=Path('runs/balance01')
key='toInt64(toUnixTimestamp(timestamp))+28800'
def wall(t):return dt.datetime.fromtimestamp(int(t),dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
def inputs(table,cols):
    assert __debug__ and re.fullmatch(r'[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+',table)
    assert len(set(cols))==8 and all(re.fullmatch('[A-Za-z0-9_]+',k) for k in cols)
    t=np.load(R/'sample.npz')['t']
    return [c+'_mean' for c in cols],f"timestamp>='{wall(t[0])}' AND timestamp<'{wall(t[-1]+800)}'"
def extract(query,table,where,rows,items):
    secs=np.unique(np.asarray(rows,dtype=int))
    assert len(secs)<30000
    if not len(secs):return {}
    ix=','.join(str(int(k)) for k in secs)
    sql=f"""SELECT {key} AS t,toUnixTimestamp64Milli(timestamp)%1000,{','.join(items)}
     FROM {table} WHERE {where} AND intDiv(({key}),60) IN ({ix}) ORDER BY t"""
    data={}
    for t,b,*row in query(sql):
        if t in data or b!=0:data[t]=None
        else:data[t]=row
    return data
def get(data,start,length):
    a=[data.get(i) for i in range(start,start+length)]
    if any(x is None for x in a):return
    arr=np.array(a,float)
    if np.isfinite(arr).all():return arr
def fractions(n):
    j=np.where(n[60:]<=4000)[0][0]+60
    f=(n[59]-7000)/(n[59]-n[60])
    b=(n[j-1]-4000)/(n[j-1]-n[j])
    return j,f,b,j-60+b-f
def lock(query,table,cols):
    assert not (R/'eligibility.npz').exists()
    c,where=inputs(table,cols)
    ng=c[0]
    # A crossing can lie wholly inside one clock minute or straddle consecutive minutes.
    sql=f"""SELECT intDiv(({key}),60) AS m,min({ng}) AS low,max({ng}) AS high
          FROM {table} WHERE {where} GROUP BY m ORDER BY m"""
    ranges={m:(a,b) for m,a,b in query(sql) if a is not None and b is not None}
    mins=[m for m,(a,b) in ranges.items() if a<=7000 and max(b,ranges.get(m-1,(0,0))[1])>7000]
    dat=extract(query,table,where,[s for m in mins for s in range(m-1,m+3)],c[:3])
    stages=np.zeros(6,int);out=[];when=[]
    for t in sorted(dat):
        if (t//60) not in mins or dat[t] is None or dat.get(t-1) is None:continue
        prev=dat[t-1][0];cur=dat[t][0]
        if prev is None or cur is None or not prev>7000>=cur:continue
        stages[0]+=1
        a=get(dat,t-60,181)
        if a is None:continue
        stages[1]+=1
        n=a[:,0]
        if n[:60].max()<=9000 or n[60:].min()>=1000:continue
        stages[2]+=1
        j,f,b,duration=fractions(n)
        if duration<3 or np.diff(n[59:j+1]).max()>100:continue
        stages[3]+=1
        if not (np.abs(a[59:j+1,1:])<=[100,200]).all():continue
        stages[4]+=1
        # Group by adjacency of eligible events, keep the first, never replace it.
        if not when or t-when[-1]>=86400:
            out.append((t,a));stages[5]+=1
        when.append(t)
    T=np.array([t for t,_ in out],int)
    X=np.array([x for _,x in out]).reshape(-1,181,3)
    np.savez(R/'eligibility.npz',times=T,x=X,eligible=np.asarray(when),stages=stages)
    print('stages',stages)
    print('sealed',hashlib.sha256((R/'eligibility.npz').read_bytes()).hexdigest()[:16])
def evaluate(query,table,cols):
    source=R/'eligibility.npz'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    c,where=inputs(table,cols)
    s=np.load(source);T=s['times'];X=s['x']
    assert len(T)==s['stages'][-1] and (np.diff(T)>=86400).all()
    data=extract(query,table,where,[k for t in T for k in range(t//60-1,t//60+3)],c[3:])
    usable=[];stored=[]
    for t,a in zip(T,X):
        o=get(data,t-60,181)
        if o is None:continue
        n=a[:,0]
        j,f,b,sec=fractions(n)
        pre=o[59]+f*(o[60]-o[59])
        post=o[j-1]+b*(o[j]-o[j-1])
        delta=post-pre
        # positive drop, signed change in specific rotational energy
        usable.append([sec,-1000*delta[0],delta[1:3].mean(),delta[3],pre[4],post[4],
          .5*(np.pi/30)**2*(4000**2-7000**2)/sec,.5*(np.pi/30)**2*(post[4]**2-pre[4]**2)/sec])
        stored.append(o)
    arr=np.asarray(usable).reshape(-1,8)
    assert digest==hashlib.sha256(source.read_bytes()).hexdigest()
    np.savez(R/'physical.npz',o=np.array(stored),obs=arr,seal=digest)
    meta=dict(stages=s['stages'].tolist(),complete=len(arr),decline=int((arr[:,1]>0).sum()),
        npt_positive_both=int((arr[:,4:6].min(1)>0).sum()),vane_nonzero=int((np.abs(arr[:,3])>1.e-9).sum()),
        passes=bool(len(arr)>=12 and (arr[:,1]>0).mean()>=.90))
    if len(arr):
        for j,name in enumerate(['seconds','outlet_drop_kpa','inlet_change_c','vane_change_degree',
          'npt_start','npt_end','dEg_per_J_per_sec','dEp_per_J_per_sec']):
            meta[name]=np.percentile(arr[:,j],[25,50,75]).tolist()
    (D/'capacity.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)
