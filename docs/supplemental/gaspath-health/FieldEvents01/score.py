"""Frozen residual overlap and sensitivity audit. No model or threshold fitting."""
from pathlib import Path
import numpy as np
import csv,json
R=Path('runs/field_events01')
Q=Path('runs/s55_codex')
D=Path('reports/field_events01')
sealed=np.load(Q/'sealed.npz')
rows=list(csv.DictReader(Path('reports/s55_codex/metrics.csv').read_text().splitlines()))
alerts=np.load(R/'alerts.npz')
t=alerts['t'];v=alerts['v']
assert (np.diff(t)>0).all() and v.shape==(len(t),4)
days=np.unique(t//86400)
assert np.all(np.r_[True,np.diff(t)>1] <= np.r_[np.diff(t)==1,False])
def n(a):return int(np.sum(a))
def weighted(g):
    _,j,c=np.unique(g,return_inverse=True,return_counts=True)
    return 1./(len(c)*c[j])
def sensitivity(r,g,L,ref):
    w=weighted(g)
    hit=(abs(r)>L).any(1)
    # Each direction has half the weight. A pre-existing alarm cannot be a new detection.
    margin=np.r_[L[-1]-r[:,-1],L[-1]+r[:,-1]]*960/481
    wt=np.tile(w*(~hit)/2,2)
    ix=np.argsort(margin)
    target=.8
    j=np.searchsorted(np.cumsum(wt[ix]),target,side='right')
    mdo=float(margin[ix[j]]) if j<len(ix) else None
    stats={str(z):float(wt[margin<z].sum()) for z in (.5,1,2,3,5)}
    assert abs(w@hit-float(ref['bg']))<1e-10 and abs(stats['1']-float(ref['rampT']))<1e-10
    assert np.isclose(wt.sum()+w@hit,1)
    # Independent check with full 3-channel alarm logic, no precision-sensitive strict tie.
    for z in (.5,1,2,3,5):
        both=0.
        for s in (-1,1):
            alt=r.copy();alt[:,-1]+=s*z*np.mean(np.arange(1,481)/480.)
            both+=.5*w@((~hit)&(abs(alt)>L).any(1))
        assert abs(stats[str(z)]-both)<1e-10
    return dict(bg=float(w@hit),added=stats,mdo80_infimum=mdo)
def desc(r,L,ii):
    if not len(ii):return {'windows':0}
    z=abs(r[ii])/L
    return dict(windows=len(ii),signed_median=np.median(r[ii],axis=0).tolist(),
                median_score=float(np.median(z.max(1))),peak=float(np.max(z)),
                alarms=n(z.max(1)>1),by_channel=(z>1).sum(0).tolist())
def evaluate(tag):
    src=np.load('runs/s46_codex/'+('episodes' if tag=='original' else 'offset')+'.npz')
    data=np.load(Q/(tag+'.npz'));j=data['i'];pick=data['phase']==2
    np.testing.assert_array_equal(src['g'][j],data['g'])
    np.testing.assert_array_equal(src['p'][j],data['phase'])
    ii=j[pick];start=src['t'][ii];g=src['g'][ii];active=src['active'][ii]
    assert (np.diff(start)>=1800).all()
    assert len(np.unique(g))==30 and len(start)==(17708 if tag=='original' else 17652)
    assert np.array_equal(active,data['active'][pick])
    hist,now,last=[np.searchsorted(t,start+a) for a in (0,320,800)]
    event=last>now
    inhist=now>hist
    pos=np.flatnonzero(event)
    # Do not count the two shifted grids as separate events.
    all_late=(t>=np.datetime64('2024-01-01T00:00:00','s').astype('int64'))
    no_event=~np.isin(start//86400,days)&~np.isin((start+799)//86400,days)
    assert not (event&no_event).any()
    power=src['x'][ii,:,0].astype(float)
    X=np.column_stack([src['c'][ii],np.ptp(power[:,312:],axis=1),power[:,-8:].mean(1)])
    tol=np.array([200.,2.,.5,100.,100.])
    used=~no_event.copy()
    a=[];b=[]
    for k in pos:
        dist=abs(X[k]-X)/tol
        pool=np.flatnonzero((~used)&(g==g[k])&(abs(start-start[k])<=86400)&(dist<=1).all(1))
        if len(pool):
            m=pool[np.argmin((dist[pool]**2).sum(1))]
            used[m]=True
            a.append(k);b.append(m)
    a=np.asarray(a,int);b=np.asarray(b,int)
    assert np.array_equal(g[a],g[b]) and len(set(b))==len(b)
    subset=np.concatenate([np.arange(now[i],last[i]) for i in pos]) if len(pos) else np.empty(0,int)
    info=dict(candidate_days=int(len(np.unique(t[all_late]//86400))),candidate_s=n(all_late),
              in_history_only=n(inhist&~event),in_score_only=n(event&~inhist),in_both=n(event&inhist),
              score_days=len(np.unique(t[subset]//86400)),score_groups=len(np.unique(g[pos])),
              history_s=n(now-hist),observed_s=len(subset),outside_s=n(all_late)-n(last-hist),
              active_windows=n(active&event),pairs=len(a),paired_groups=len(np.unique(g[a])),
              paired_max_gap=np.max(abs(X[a]-X[b]),axis=0).tolist() if len(b) else [],
              front_gt_total_s=n(v[subset,0]>v[subset,1]),by_model={})
    for model in ('parallel_pre','tcn_ensemble'):
        r=data[model][pick]
        assert np.isfinite(r).all()
        assert np.max(abs(data['blocks_'+model][pick].mean(1)-r))<1e-9
        L=sealed['bounds'][list(sealed['method']).index(model),4:7]
        results=dict(exposed=desc(r,L,pos),history_only=desc(r,L,np.flatnonzero(inhist&~event)),
                     matched_event=desc(r,L,a),matched_control=desc(r,L,b))
        if len(a):
            w=weighted(g[a]);z=(abs(r)/L).max(1)
            results.update(score_diff=float(w@(z[a]-z[b])),
                    alarm_diff=float(w@((z[a]>1).astype(float)-(z[b]>1).astype(float))),
                    signed_diff=(w@(r[a]-r[b])).tolist())
        for name,mask in [('all',np.ones(len(g),bool)),('active',active)]:
            ref,=[row for row in rows if row['clock']==tag and row['model']==model and row['subset']==name]
            results[name]=sensitivity(r[mask],g[mask],L,ref)
        info['by_model'][model]=results
    return info
def main():
    result={k:evaluate(k) for k in ('original','other')}
    later=t//86400>=np.datetime64('2024-01-01','D').astype(int)
    result['exposure']=dict(days=len(np.unique(t[later]//86400)),front_gt_total_s=n(later&(v[:,0]>v[:,1])),
                        negative_final_s=n(later&(v[:,2]<0)),candidate_s=n(later))
    print(result['exposure'])
    for k in ('original','other'):
        print(k,{a:b for a,b in result[k].items() if a!='by_model'})
        for model,x in result[k]['by_model'].items():
            print(model, x['exposed'],x.get('score_diff'),x['active'])
    (D/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
