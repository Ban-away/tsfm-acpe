"""Aggregate the registered physical checks, never individual windows."""
from probe import np,R,D,signature
import json,csv
def write(key,out):
    with (D/(key+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        w.writeheader();w.writerows(out)
def records():
    a=np.load('runs/s46_codex/episodes.npz')
    sel=a['p']==0
    return [a[k][sel] for k in ['g','folds','active']]
def by(x,g):
    return np.array([x[g==i].mean() for i in np.unique(g)])
def effect(x,y,g,f):
    l=by(abs(x),g);r=by(abs(y),g)
    delta=l-r
    boot=np.random.default_rng(4601).integers(len(l),size=(5000,len(l)))
    lo,hi=np.quantile(delta[boot].mean(1),[.025,.975])
    rows=dict(ref=l.mean(),add=r.mean(),net=delta.mean(),lo=lo,hi=hi,
        reduction_pct=100*(1-r.mean()/l.mean()),better=int((delta>0).sum()))
    for j in range(4):
        k=f==j
        rows['net_fold'+str(j)]=by(abs(x[k])-abs(y[k]),g[k]).mean()
    return rows
def evaluate():
    g,f,active=records()
    kinds=['RB','RC','TB','TC']
    coef={k:[] for k in kinds}
    result={k+s:np.full((len(g),30),np.nan) for k in kinds for s in ('','plus')}
    audit=[];seen=np.zeros(len(g))
    stamp=signature()
    for j in range(4):
        with np.load(R/f'res{j}.npz') as a:
            assert str(a['source'])==stamp
            assert np.array_equal(a['te'],np.flatnonzero(f==j))
            seen[a['te']]+=1
            audit.append(a['meta'].tolist())
            for k in kinds:coef[k].append(float(np.median(a['beta'+k+'plus'][:,-1])))
            for k in result:result[k][a['te']]=a[k]
    assert np.all(seen==1) and all(np.isfinite(r).all() for r in result.values())
    raw=np.load(R/'raw_blocks.npy')
    v=raw[:,1:]-raw[:,:1]
    dp=v[:,:,1];step=v[:,:,3]
    extra=dp-v[:,:,0]-v[:,:,2]
    l=raw[:,1:,9]-raw[:,:1,10];h=raw[:,1:,10]-raw[:,:1,9]
    assert np.max(l-extra)<1e-9 and np.max(extra-h)<1e-9
    points=[];gain=[];phy=[]
    for label,m in [('active',active),('all',np.ones_like(active,dtype=bool))]:
        n=int(m.sum())
        header=dict(scope=label,n=n,segments=len(np.unique(g[m])))
        meta=effect(dp[m],extra[m],g[m],f[m])
        phy.append(dict(**header,**meta))
        inside=(l[m]<=1e-9)&(h[m]>=-1e-9)
        # compare the last block's power change with the last block's total drop change
        ab=dp[m,-1]*step[m,-1]
        points.append(dict(**header,blocks=n*30,compatible=int(inside.sum()),
            compatible_seg_pct=100*by(inside,g[m]).mean(),negative=int((h[m]<-1e-9).sum()),
            positive=int((l[m]>1e-9).sum()),load_same=int((ab>0).sum()),load_opp=int((ab<0).sum()),
            load_zero=int((ab==0).sum())))
        for k in kinds:
            stat=effect(result[k][m],result[k+'plus'][m],g[m],f[m])
            gain.append(dict(**header,design=k,**stat))
    write('closure',points);write('dynamic',phy);write('effect',gain)
    status={}
    for k in kinds:
        v,whole=[r for r in gain if r['design']==k]
        status[k]=dict(three=bool(v['reduction_pct']>=3),interval=bool(v['lo']>0),
                 consistent=all(v['net_fold'+str(i)]>0 for i in range(4)),
                 no_harm=bool(whole['net']>=0),expected_sign=all(j<0 for j in coef[k]) if 'C' in k else None)
    passes=all(b for row in status.values() for b in row.values() if b is not None)
    data=np.load(R/'ready.npz')
    summary=dict(audit_columns=['fold','train','test','history_gap','future_gap','native_replay_gap'],
        checks=audit,db_max_gap=data['gaps'].tolist(),context_max_gap=data['cg'].tolist(),
        slope=coef,pass_components=status,passed=passes)
    (D/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('registered checks',status,flush=True)
if __name__=='__main__':evaluate()
