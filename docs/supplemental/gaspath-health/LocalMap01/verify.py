"""Independent CPU reconstruction and binary edge selection. Never reads the discharge column."""
import numpy as np,pandas as pd,hashlib,json,csv
from pathlib import Path
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
R=Path('runs/localmap01');D=Path('reports/localmap01')
A=np.load(R/'sealed.npz')
assert __debug__ and not A['passed']
def file_digest(src):
    h=hashlib.sha256()
    for f in src:h.update(f.read_bytes())
    return h.hexdigest()
assert str(A['source'])==file_digest([D/n for n in ['protocol.md','scan.py','pair.py']])
s=pd.read_pickle('runs/sec_v4/minmask.pkl')
e=np.load('runs/s46_codex/episodes.npz')
groups=e['g'];period=e['p'];folds=e['folds']
fitting=np.unique(groups[period==0])
assert len(fitting)==27 and not np.isin(fitting,groups[period!=0]).any()
assert not s.index.duplicated().any()
def check(gno,group):
    a=np.load(R/f'segment{gno}.npz')
    assert set(folds[groups==group])=={int(a['fold'])}
    idx=s.index[(s.segment==group)&s.usable].to_numpy(dtype='datetime64[s]').astype('int64')
    assert np.all(np.diff(idx)==60)
    lo=idx.min();hi=idx.max()+60
    # Reconstruct a regular time grid, including gaps. Form 8-second means before sliding.
    times=np.arange(lo,hi);first=(-lo)%8
    pool=np.full((len(times),7),np.nan)
    for m in np.unique(times[::3600].astype('datetime64[s]').astype('datetime64[M]').astype(str)).tolist()+[str(np.datetime64(int(hi-1),'s').astype('datetime64[M]'))]:
        if 'visited' not in locals():visited=set()
        if m in visited:continue
        visited.add(m)
        cache=np.load('runs/s23_codex/monthly/'+m.replace('-','')+'.npy',mmap_mode='r')
        take=np.flatnonzero((cache[:,0]>=lo)&(cache[:,0]<hi))
        t=cache[take,0].astype('int64')
        assert len(np.unique(t))==len(t)
        for c0,c1 in enumerate((2,4,5,7,8,9,10)):pool[t-lo,c0]=cache[take,c1]
    J=(len(times)-first)//8
    seg=pool[first:first+8*J].reshape(J,8,7)
    pos=times[first:first+8*J:8][:-4]
    def roll(z):return np.lib.stride_tricks.sliding_window_view(z,5,axis=0)
    continuous=~np.isnan(seg).all(2).any(1)
    ok=np.isfinite(seg).all((1,2))&(seg[:,:,0].min(1)>=1200)&(seg[:,:,2].min(1)>=10000)&(seg[:,:,6].min(1)>=7000)
    tm=(seg[:,:,3]+seg[:,:,4])*.5
    b=seg.mean(1)
    b[:,3]=(seg[:,:,2]*np.sqrt(288.15/(tm+273.15))).mean(1)
    b[:,4]=tm.mean(1)
    steps=roll(b).transpose(0,2,1)
    good=roll(ok).all(1)
    env=good&(np.ptp(steps[:,:,4],1)<=1.000000001)&(np.ptp(steps[:,:,5],1)<=.500000001)
    quiet=env&(pos%40==0)&(np.ptp(steps[:,:,0],1)<=5.000000001)
    dp=steps[:,-1,0]-steps[:,0,0]
    active=env&(abs(dp)>=59.999999999)&(abs(dp)<=600.000000001)
    for left in range(4):
        for right in range(left+1,5):
            active&=np.sign(dp)*(steps[:,right,0]-steps[:,left,0])>=-25.000000001
    q=steps[quiet,-1,2:4]-steps[quiet,0,2:4]
    cnt=np.array([len(pos),roll(continuous).all(1).sum(),good.sum(),env.sum(),quiet.sum(),active.sum()])
    assert np.array_equal(cnt,a['count']),(gno,cnt,a['count'])
    assert np.array_equal(pos[active],a['t'])
    gap=max(np.max(abs(q-a['quiet']),initial=0),np.max(abs(steps[active]-a['b']),initial=0))
    assert gap<1.e-8
    return int(a['fold']),np.median(abs(q-np.median(q,axis=0)),axis=0)*1.4826,len(q),pos[active],steps[active],gap
def size_check(edges,n,chosen):
    if not edges:
        assert len(chosen)==0
        return
    ij=np.array([k for k in edges],int)
    scores=np.array(list(edges.values()))
    m=len(ij)
    constraint=coo_matrix((np.ones(2*m),(ij.ravel(),np.arange(m).repeat(2))),shape=(n,m)).tocsc()
    # Integer programme: use every endpoint at most once, first optimise count, then physical cost.
    first=LinearConstraint(constraint,ub=1)
    def opt(c,cons):
        sol=milp(c=c,integrality=np.ones(m),bounds=Bounds(0,1),constraints=cons,options={'mip_rel_gap':0.})
        assert sol.success
        return sol
    mx=opt(-np.ones(m),first)
    assert abs(mx.fun+len(chosen))<1.e-6
    second=LinearConstraint(np.ones((1,m)),lb=len(chosen),ub=len(chosen))
    cost=opt(scores,[first,second]).fun
    assert abs(cost-sum(edges[k] for k in chosen))<1e-6,(cost,chosen)
def audit(i,t,b,sig):
    vals=b[:,-1]-b[:,0]
    ids=np.where((np.abs(vals[:,2:4])>=np.maximum(20,5*sig)-1e-8).all(1)&
        (vals[:,2]*vals[:,3]>0)&(abs(vals[:,2:4])/b[:,0,2:4]<=.02+1e-12).all(1))[0]
    chosen=set()
    for j in sorted(ids,key=lambda j:(-round(abs(vals[j,0]),8),t[j])):
        if all(abs(t[j]-t[v])>=160 for v in chosen):chosen.add(j)
    for label,ix in [('primary',np.array(sorted(chosen),int)),('all_starts',ids)]:
        key=label+'_nodes_'+str(i)
        tt=t[ix];B=b[ix];Z=vals[ix];L=len(tt)
        assert np.array_equal(tt,A[key])
        out=[];summary=np.zeros((6,3),int)
        checks={k:{} for k in ['common','A','same_stroke','diff_speed','B']}
        for j in range(L):
            candidates=np.arange(np.searchsorted(tt,tt[j]+160),np.searchsorted(tt,tt[j]+86400,side='right'))
            r=candidates[(np.sign(Z[candidates,0])==np.sign(Z[j,0]))&(np.sign(Z[candidates,3])==np.sign(Z[j,3]))]
            z=Z[r]-Z[j]
            diff=B[r]-B[j]
            matched=abs(z[:,1])<=.05000001
            excite=(z[:,2]*z[:,3]>0)&(abs(z[:,2:4])>=np.maximum(15,3*np.sqrt(2)*sig)-1e-8).all(1)
            def count(stage,ok):
                summary[stage]+=[sum(ok),sum(ok&matched),sum(ok&matched&excite)]
            ok=np.ones(len(r),bool)
            count(0,ok)
            ratio=np.abs(Z[r,0]/Z[j,0])
            ok&=(np.max(abs(diff[:,[0,4],0]),1)<=25.00000001)&(np.maximum(ratio,1/ratio)<=1.250000001)
            count(1,ok)
            ok&=(np.max(abs(diff[:,[0,4],4]),1)<=.500000001)&(np.max(abs(diff[:,[0,4],5]),1)<=.300000001)
            count(2,ok)
            ok&=np.max(abs(diff[:,:,6]),1)<=20.00000001
            count(3,ok)
            ok&=np.max(abs(diff[:,0,2:4]),1)<=20.00000001
            count(4,ok)
            ok&=np.max(abs(diff[:,:,1]),1)<=.200000001
            count(5,ok)
            for v in np.flatnonzero(ok):
                k=int(r[v]);dz=z[v];gap=diff[v]
                x=abs(Z[k,2:4]/Z[j,2:4])
                repeat=max(abs(dz[2:4]))<=10.00000001 and max(np.maximum(x,1/x))<=1.25000001
                normal=[(tt[k]-tt[j])/86400,np.log(ratio[v])/np.log(1.25),*gap[[0,4],0]/25,*gap[[0,4],4]/.5,*gap[[0,4],5]/.3,*gap[:,6]/20,*gap[0,2:4]/20,*gap[:,1]/.2]
                cost=sum(x*x for x in normal)
                flags=[True,repeat,matched[v],excite[v],matched[v]&excite[v]]
                for key,value in zip(checks,flags):
                    if value:checks[key][(j,k)]=cost
                out.append([j,k,cost,*flags[1:],*abs(dz[2:4]),abs(dz[1])])
                if matched[v] and dz[2]*dz[3]>0:margin[label].append(min(abs(dz[2:4])/(3*np.sqrt(2)*sig)))
        edges=np.asarray(out).reshape(-1,10)
        stored=A[label+'_edges_'+str(i)]
        assert edges.shape==stored.shape and np.max(abs(edges-stored),initial=0)<1e-7,(i,label)
        stage[label].append(summary)
        if label=='primary':
            for name,pop in checks.items():
                ts=A['s'+str(i)+'_'+name]
                assert len(np.unique(ts))==ts.size
                idx=[tuple(row) for row in np.searchsorted(tt,ts)]
                size_check(pop,len(tt),idx)
                matches[name].append(len(idx))
                if name in ('A','B'):
                    expected=B[np.searchsorted(tt,ts)]
                    assert np.max(abs(expected-A['blocks'+str(i)+'_'+name]),initial=0)<1e-8
        else:
            # Dynamic programme for largest disjoint set of endpoints, then upper-bound edges.
            for name,pop in checks.items():
                node_time=tt[sorted(set(v for pair in pop for v in pair))]
                cap=[0]
                for j,end in enumerate(node_time):
                    start=np.searchsorted(node_time,end-160,side='right')
                    cap.append(max(cap[-1],1+cap[start]))
                limits[name].append(min(len(pop),cap[-1]//2))
if __name__=='__main__':
    assert __debug__
    sets=[check(j,k) for j,k in enumerate(fitting)]
    print('verified source',max(a[-1] for a in sets),flush=True)
    labels=['primary','all_starts']
    stage={k:[] for k in labels};margin={k:[] for k in labels}
    matches={k:[] for k in ['common','A','same_stroke','diff_speed','B']};limits={k:[] for k in matches}
    for i,(fold,_,_,t,b,gap) in enumerate(sets):
        sig=np.median([q[1] for q in sets if q[0]!=fold and q[2]>=30],0)
        assert abs(sig-A['scales'][fold]).max()<1.e-8
        audit(i,t,b,sig)
    rows={(d['pool'],d['stage']):[int(d[x]) for x in ['total','segments','largest']] for d in csv.DictReader((D/'counts.csv').open())}
    for label,counts,prefix in [('primary',matches,'pairs_'),('all_starts',limits,'bound_')]:
        for key,n in counts.items():
            assert rows[label,prefix+key]==[sum(n),np.count_nonzero(n),max(n)]
    diagnosis=[]
    for lab in labels:
        ar=np.array(stage[lab])
        for j,name in enumerate(['same_sign_time','load','intake','pt','initial','vane']):
            assert ar[:,j,0].sum()==rows[lab,name][0]
            diagnosis.append(dict(pool=lab,stage=name,candidate=int(ar[:,j,0].sum()),stroke=int(ar[:,j,1].sum()),
                split_both=int(ar[:,j,2].sum()),split_segments=int((ar[:,j,2]>0).sum())))
    with (D/'diagnosis.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(diagnosis[0]),lineterminator='\n')
        w.writeheader();w.writerows(diagnosis)
    stats={'segments':len(sets),'max_abs_error':float(max(z[-1] for z in sets)),'passed':True,'pressure_opened':False}
    for label,v in margin.items():
        stats[label]=dict(n=len(v),margin_max=float(max(v)),above=int((np.array(v)>=1).sum()))
    stats['sealed_sha256']=file_digest([R/'sealed.npz'])
    (D/'verification.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
