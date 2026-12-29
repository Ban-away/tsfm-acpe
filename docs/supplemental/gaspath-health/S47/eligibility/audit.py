"""Audit time coverage and previous use without evaluating models."""
import http.client,sys,os,re
def credentials():
    return sys.stdin.readline().strip(),sys.stdin.readline().strip()
def query(s,auth):
    assert s.lstrip().upper().startswith('SELECT')
    c=http.client.HTTPConnection('127.0.0.1',8123,timeout=145)
    c.request('POST','/?database='+db+'&readonly=1&max_threads=2&max_execution_time=120&max_memory_usage=800000000&max_block_size=8192',body=s.encode(),headers={'X-ClickHouse-User':auth[0],'X-ClickHouse-Key':auth[1]})
    r=c.getresponse();b=r.read();c.close()
    if r.status!=200:raise RuntimeError(r.status,re.findall(rb'\([A-Z_]+\)',b[:500]))
    return b

from pathlib import Path
import numpy as np
import pandas as pd
import csv,fcntl
D=Path(__file__).resolve().parent
R=Path('runs')
def report(name,fields,rows):
    fname=D/(name+'.csv')
    tmp=fname.with_suffix('.partial')
    with tmp.open('w',encoding='utf8',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(fields.split())
        w.writerows(rows)
    tmp.replace(fname)

def source(key):
    s=os.environ[key]
    assert re.fullmatch('[a-zA-Z0-9_]+',s)
    return s
db=source('DB_SOURCE')
aux=source('AUX_SOURCE')
minute=source('MIN_SOURCE')
second=source('SEC_SOURCE')
stream=source('STREAM_SOURCE')

def clock(begin,end,offset):
    # Half-open intervals. The first endpoint must permit 800 measured seconds.
    return np.arange(((begin+800-offset+1799)//1800)*1800+offset,end+1,1800,dtype=np.int64)-800

def additional(auth):
    def scalar(sql):
        return [int(v) for v in query(sql,auth).split()]
    # Catalog is a coverage check, not evidence of unit identity.
    raw=query(f"""SELECT database,name,total_rows FROM system.tables
        WHERE database IN ('{db}','{aux}') AND total_rows>0 AND
        (database,name) IN (SELECT database,table FROM system.columns
        WHERE database IN ('{db}','{aux}') GROUP BY database,table
        HAVING countIf(name IN ('timestamp','source_timestamp'))>0
        AND countIf(name IN ('P155','P155_mean','P262','P262_mean','P279','P279_mean'))>0)""",auth)
    inventory={(a,b):int(n) for a,b,n in [row.split() for row in raw.decode().splitlines()]}
    known={minute,second,stream,stream+'_min',stream+'_sec',stream+'_hour'}
    assert set(inventory)=={(db,t) for t in known},'inventory change, review required'
    sec=stream+'_sec'; mins=stream+'_min'
    dt=lambda name: np.frombuffer(query('SELECT toUnixTimestamp64Milli(timestamp) FROM '+name+' ORDER BY timestamp FORMAT RowBinary',auth),'<i8')
    s=dt(sec);m=dt(mins)
    assert len(s)==inventory[db,sec] and len(m)==inventory[db,mins]
    assert len(s)>0 and len(m)>0 and np.all(np.diff(s)==1000) and np.all(np.diff(m)==60000)
    assert (s%1000==0).all() and (m%60000==0).all()
    left=s[0]//1000+28800;end=s[-1]//1000+28801
    a=[clock(left,end,k) for k in (0,900)]
    newer,=scalar(f"SELECT min(timestamp)>(SELECT max(timestamp) FROM {second}) FROM {sec}")
    counts,=scalar(f"""SELECT countIf(name IN ('P155_count','P262_count','P60_count','P279_count'))
        FROM system.columns WHERE database='{db}' AND table='{mins}'""")
    idcols,=scalar(f"""SELECT countDistinct(name) FROM system.columns
        WHERE database='{db}' AND table IN ('{stream}','{sec}','{mins}') AND
        match(lower(name),'^(engine|turbine|device|plant|asset|unit)(_?(id|no|code|number))?$')""")
    # Count acquisition stretches. This does not establish device identity or healthy operation.
    blocks=int(len(s)>0)+int((np.diff(s)>1000).sum())
    agg=[len(inventory),inventory[db,stream],len(s),len(m),inventory[db,stream+'_hour'],newer,
         len(a[0]),len(a[1]),blocks,counts,idcols]
    report('additional','nonempty_series_tables input_rows seconds minutes hours later_than_archive primary_capacity shifted_capacity contiguous_blocks per_signal_count_fields standard_unit_id_columns',[agg])
    return inventory

# The archive field missing_end_month counts window ends outside all loaded chunk ranges.
def read_tags(m):
    tags={}
    tm=m.index.to_numpy(dtype='datetime64[m]').astype(int)
    for key,label in [('s46_codex/episodes','main'),('s46_codex/offset','offset'),
                      ('s26_codex/aligned','aligned'),('s23_codex/actual','power'),
                      ('s23_codex/holds','holds'),('s23_codex/events','events'),
                      ('s29_codex/pair_index','pair'),('s29_codex/grid','grid')]:
        with np.load(R/(key+'.npz')) as z:
            u=z['t']//60;g=z['g']
            i=np.searchsorted(tm,u)
            assert np.array_equal(tm[i],u) and np.all(m.usable.values[i])
            assert np.array_equal(m.segment.values[i],g)
            tags[label]=set(g)
    with np.load(R/'s36_codex/bench.npz') as z:
        g=z['g'];p=z['p']
        tags['bench']=set(g)
        split={j:set(g[p==j]) for j in range(4)}
    with np.load(R/'sec_v5/base.npz') as z:
        assert np.array_equal(m.segment.values[z['q']],z['s'])
        tags['minute']=set(z['s'])
    with np.load(R/'s31_codex/extend.npz') as z:
        # Its g is a compact sequence number. Rejoin using the minute index.
        j=z['minute']
        assert m.usable.values[j].all()
        tags['extended']=set(m.segment.values[j])
    assert tags['extended']==tags['minute']
    return tags,split

def index(m):
    q=m[m.usable]
    t=q.index.to_numpy(dtype='datetime64[s]').astype(int)
    g=q.segment.to_numpy()
    first=np.r_[0,1+np.flatnonzero(g[1:]!=g[:-1])]
    last=np.r_[first[1:],len(g)]-1
    assert len(set(g[first]))==len(first)
    assert np.all(t[last]-t[first]==(last-first)*60)
    parts=np.array(['fit','cal','late'])
    cuts=np.array(['2023','2024'],dtype='datetime64[s]').astype(int)
    stage=np.searchsorted(cuts,t[first],side='right')
    assert (stage==np.searchsorted(cuts,t[last],side='right')).all()
    groups={name:set(g[first][stage==k]) for k,name in enumerate(parts)}
    groups['all']=set(g[first])
    long=set(g[first][last-first>=13])
    rows=[]
    for a,b in zip(first,last):
        for off in (0,900):
            rows.extend((int(u),g[a],off) for u in clock(t[a],t[b]+60,off))
    arr=np.array(sorted(rows),dtype=np.int64)
    assert np.diff(arr[:,0]).min()>=900
    assert set(arr[:,1])<=long
    return arr,groups,long

def archived(auth,inventory,m,arr):
    minute_stamps=np.frombuffer(query(f"SELECT toUnixTimestamp64Milli(timestamp) FROM {minute} ORDER BY timestamp FORMAT RowBinary",auth),'<i8')
    assert np.array_equal(minute_stamps+28800000,m.index.to_numpy(dtype='datetime64[ms]').astype('int64'))
    assert inventory[db,minute]==len(m)
    print('minute index verified',len(m),flush=True)
    paths=sorted((R/'s23_codex/monthly').glob('??????.npy'))
    starts=arr[:,0];stop=starts+799
    seen=np.zeros(len(arr),dtype=int)
    ok=np.zeros(len(arr),dtype=bool)
    prev=np.empty((0,19));n=0
    for k,p in enumerate(paths,1):
        x=np.load(p,mmap_mode='r')
        assert x.shape[1]==19
        # Compare the timestamp column only. No database changes or raw exports.
        s=np.frombuffer(query(f"SELECT toUnixTimestamp64Milli(timestamp) FROM {second} WHERE toYYYYMM(timestamp)={int(p.stem)} ORDER BY timestamp FORMAT RowBinary",auth),'<i8')
        assert np.array_equal(s+28800000,1000*x[:,0]) and np.all(np.diff(s)>0)
        if len(prev):assert x[0,0]>prev[-1,0]
        n+=len(s)
        t=np.r_[prev[:,0],x[:,0]]
        z=np.flatnonzero((stop>=x[0,0])&(stop<=x[-1,0]))
        for a in range(0,len(z),96):
            j=z[a:a+96]
            # Pull only candidate seconds from the already verified previous suffix and this month.
            ix=np.searchsorted(t,starts[j])[:,None]+np.arange(800)
            sel=ix-len(prev)
            w=x[sel.clip(0,len(x)-1)]
            if np.any(sel<0):w[sel<0]=prev[sel[sel<0]]
            good=((w[:,:,0]==starts[j,None]+np.arange(800)) & np.isfinite(w).all(-1)
                  & (w[:,:,2]>=1200) & (w[:,:,5]>=10000) & (w[:,:,10]>=7000))
            ok[j]=good.all(1);seen[j]+=1
        prev=x[-800:].copy()
        if k%12==0:print('verified months',k,flush=True)
    assert n==inventory[db,second]==int((R/'s23_codex/seconds.ok').read_text())
    assert seen.max()==1 and np.all(seen[ok]==1)
    report('archive','months minute_rows second_rows minute_mismatch second_mismatch time_candidates missing_end_month valid_windows',
           [[len(paths),len(m),n,0,0,len(arr),sum(seen==0),ok.sum()]])
    return ok

def verify_prior(arr,ok,split):
    keys=['episodes','offset']
    for off,name in enumerate(keys):
        with np.load(R/('s46_codex/'+name+'.npz')) as z:
            for ph in ([0,1,2,3] if off==0 else [2,3]):
                sel=ok&(arr[:,2]==900*off)&np.isin(arr[:,1],list(split[ph]))
                mask=z['p']==ph
                got=arr[sel,:2]
                expect=np.stack([z['t'][mask],z['g'][mask]],axis=1)
                assert np.array_equal(got,expect[np.argsort(expect[:,0])]),(name,ph,len(got),len(expect))

def main():
    guard=open(D/'eligibility.lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if sys.argv[1:]==['--inventory-only']:
        additional(credentials())
        return
    assert len(sys.argv)==1
    m=pd.read_pickle(R/'sec_v4/minmask.pkl')
    assert m.index.is_unique and m.index.is_monotonic_increasing
    tags,split=read_tags(m)
    arr,periods,long=index(m)
    auth=credentials()
    inventory=additional(auth)
    ok=archived(auth,inventory,m,arr)
    verify_prior(arr,ok,split)
    old=tags['main']|tags['offset']
    exposure=old|tags['bench']|tags['aligned']
    earlier=exposure|tags['power']|tags['holds']|tags['events']|tags['pair']|tags['grid']
    reviewed=earlier|tags['extended']
    rows=[];candidate=[];chain=[]
    for name,ids in periods.items():
        either=set(arr[:,1])&ids
        o,a=[set(arr[ok&(arr[:,2]==k),1])&ids for k in (0,900)]
        full=o|a
        residual=full-reviewed
        fwd=residual&periods['late']
        rows.append([name,len(ids),len(ids&long),len(either),len(o),len(a),len(o&a),len(full),
                     len(full&old),len(full-exposure),len(full-earlier),len(residual),len(fwd)])
        candidate.append([name,*[int(sum(np.isin(arr[:,1],list(r))&(arr[:,2]==k)&ok)) for r in [full,full-old,residual] for k in [0,900]]])
        left=set(full)
        for entry in ['main','offset','bench','aligned','power','holds','events','pair','grid','extended']:
            hit=left&tags[entry]
            chain.append([name,entry,len(left),len(hit),len(left-hit)])
            left-=hit
        assert left==residual
    report('cohorts','period segments at_least_14 clock_possible primary shifted both either in_s47 after_main_bench after_prior_seconds unmatched prospective_unmatched',rows)
    report('windows','period primary shifted outside_primary outside_shifted unmatched_primary unmatched_shifted',candidate)
    report('contact','period record before removed remaining',chain)
    print('checked',rows,'window coverage',candidate,flush=True)
if __name__=='__main__':main()
