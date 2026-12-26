"""Read only archived results. Run with Python, numpy and pandas. No GPU needed."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
G = OUT.parent / 'Gemini方案改造_20261225' / 'results'
E = G / 'E8_final'
D = E / 'e8_champions'
A, B, F = 'A4_plusDQKS', 'B5_flagship_BAD_chronos2', 'full_zero_withD'
S = [42,123,456,789,2024]
key = ['family','method','seed','unit']
metrics = ['dynerr','err','earlyauc_p1','lateauc_p1','earlyauc_p2','lateauc_p2','fp100','by10','clean10']
def save(x,name):
    x.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')

raw = pd.read_csv(G/'final_summary/all_units_merged.csv')
rep = raw[raw.duplicated(key,keep=False)].groupby(key).dynerr.agg(['size','min','max']).reset_index()
save(rep,'duplicate_keys')
data = pd.concat([pd.read_csv(D/'e8_champions_units.csv'),pd.read_csv(E/'e8_orig_eval/e8_orig_units.csv')])
assert len(data)==4550 and not data.duplicated(key).any()
assert data.groupby(['family','unit','method']).seed.apply(lambda x: sorted(x)==S).all()
assert data.groupby(['family','unit']).method.nunique().eq(7).all()
assert np.isfinite(data[metrics]).all().all()
unit = data.groupby(['family','unit','method'])[metrics+['auc_full','hit']].mean().reset_index()
family = unit.groupby(['family','method']).mean(numeric_only=True).drop(columns='unit').reset_index()
save(family,'final_only_by_dataset')
macro=[]
for tag,base in [('unit130',unit),('dataset14',family),('NC9',family[family.family.str.startswith('DS')]),('AG5',family[~family.family.str.startswith('DS')]),('other10',family[~family.family.isin(['DS02','DS04','HPC','HPTLPT'])])]:
    t=base.groupby('method').mean(numeric_only=True).drop(columns='unit',errors='ignore').reset_index()
    t.insert(0,'scope',tag)
    macro.append(t)
save(pd.concat(macro),'final_only_means')

# Reproduce the archived sign-flip convention within each pair, plus a dataset sensitivity check.
tests=[]
for scope,t in [('unit130',unit),('dataset14',family)]:
    idx=['family','unit'] if scope=='unit130' else ['family']
    for x,y in [(A,F),(B,F),(A,B),(B,'e8_ymap'),(B,'lagInteract_ridge'),(B,'cnn_ae'),(B,'e8orig'),(F,'e8orig')]:
        delta=t[t.method==x].set_index(idx)[metrics]-t[t.method==y].set_index(idx)[metrics]
        delta[['dynerr','err','fp100']]*=-1
        ar=delta.to_numpy()
        n=len(ar)
        if n==14:
            signs=1.-2.*((np.arange(2**n)[:,None]>>np.arange(n))&1)
        else:
            signs=np.random.default_rng(42).choice([-1.,1.],size=(10000,n))
        p=(np.abs(signs@ar/n)>=np.abs(ar.mean(0))-1e-15).sum(0)
        p=p/len(signs) if n==14 else (p+1)/(len(signs)+1)
        order=np.argsort(p)
        holm=np.empty_like(p)
        holm[order]=np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
        for j,col in enumerate(metrics):
            tests.append([scope,x,y,col,ar[:,j].mean(),(ar[:,j]>1e-12).sum(),(ar[:,j]<-1e-12).sum(),p[j],holm[j]])
save(pd.DataFrame(tests,columns=['scope','candidate','ref','metric','gain','win','loss','p','holm9']),'paired_recheck')
# Score reconstructed solely from saved residuals, scale and flight labels.
def auc(h,z):
    h=np.sort(h)
    return (np.searchsorted(h,z,'left')+np.searchsorted(h,z,'right')).mean()/(2*len(h))
checks=[]; matches=[]; overlaps=[]; testhash={}
lookup=data.set_index(key)
for fam in sorted(data.family.unique()):
    rows=json.loads((G/'labels'/(fam+'.json')).read_text(encoding='utf-8'))
    sets=[{r[2] for r in rows if r[0]==i} for i in range(3)]
    assert not any(a&b for a,b in combinations(sets,2))
    assert all(r[6]==1 for r in rows if r[0]!=2)
    prior={r[7] for r in rows if r[0]!=2}
    # prepare_windows iterates source partitions dev, test in that order, including DS02 dev unit 20.
    tr=[r for sp in ('dev','test') for r in rows if r[0]==2 and r[1]==sp]
    testhash[fam]={r[7] for r in tr}
    overlaps.append([fam,*map(len,sets),len(tr),sum(r[7] in prior for r in tr)])
    va_n=sum(len(range(127,r[5],60)) for r in rows if r[0]==1)
    offset=va_n
    info=defaultdict(list)
    for _,_,uid,cy,start,n,hs,ph,elapsed in tr:
        ends=np.arange(127,n,60)+1
        info[uid].append((cy,hs,elapsed,ph,n,ends,slice(offset,offset+len(ends))))
        offset+=len(ends)
    for method in (A,B,F,'lagInteract_ridge'):
        for seed in (S if method!= 'lagInteract_ridge' else [42]):
            tag=f'{fam}.{method}_s{seed}'
            e=np.load(D/(tag+'.res.npy')).astype(float)
            assert e.shape==(offset,5) and np.isfinite(e).all()
            if method==B:
                e/=np.maximum(np.load(D/(tag+'.scale_b.npy')).astype(float),1e-4)
            e-=np.median(e[:va_n],axis=0)
            score=(np.abs(e)/np.maximum(np.median(np.abs(e[:va_n]),axis=0),1e-7)).max(axis=1)
            thr=np.quantile(score[:va_n],.99,method='higher')
            for uid,flights in info.items():
                neg=[];pos=[];late=[];fp=0;first=np.inf;elapsed_s=0
                hist=defaultdict(list)
                for cy,hs,phase,ph,n,ends,sl in flights:
                    v=score[sl]
                    bad=v>thr
                    on=bad[:-2]&bad[1:-1]&bad[2:]
                    hits=np.flatnonzero(on & ~np.r_[False,on[:-1]])+2 if len(on) else []
                    if hs:
                        neg.append(v);fp+=len(hits)
                    else:
                        (pos if phase<.1 else late).append(v)
                        if len(hits):first=min(first,elapsed_s+ends[hits[0]])
                        elapsed_s+=n
                    if fam.startswith('DS'):
                        # Match the same engine, exactly identical W sequence and second offset.
                        # Average healthy references within profile to avoid weighting frequent repeats.
                        if hist[ph]:
                            cmp=[((v>ref)+.5*(v==ref)).mean() for ref in hist[ph]]
                            matches.append([fam,method,seed,uid,cy,ph,'healthy_later' if hs else ('early' if phase<.1 else 'late'),len(cmp),np.mean(cmp)])
                        if hs:hist[ph].append(v)
                h=np.concatenate(neg)
                vals=[thr,auc(h,np.concatenate(pos)),auc(h,np.concatenate(late)),fp*6000/len(h),int(first<=36000),int(fp==0 and first<=36000)]
                ref=lookup.loc[(fam,method,seed,uid),['thr','earlyauc_p1','lateauc_p1','fp100','by10','clean10']].to_numpy(float)
                assert np.allclose(vals,ref,rtol=1e-7,atol=1e-9),(tag,uid,vals,ref)
                checks.append([fam,method,seed,uid,fp,first/3600,first/elapsed_s,int(fp==0),int(fp==0 and first/elapsed_s<=.5),np.abs(vals-ref).max()])
checks=pd.DataFrame(checks,columns=key+['healthy_events','first_hours','first_fraction','no_healthy_alarm','clean_by_half','max_abs_diff'])
save(checks,'event_recheck')
pairs=pd.DataFrame(matches,columns=key+['cycle','W_sha256','phase','n_reference','win_fraction'])
save(pairs,'NC_matched_flights')
score=pairs.groupby(['family','method','phase','unit','seed']).win_fraction.mean().groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).agg(['mean','size']).reset_index()
score['flights']=pairs[pairs.seed==42].groupby(['family','method','phase']).size().to_numpy()
save(score,'NC_matching_summary')
save(pd.DataFrame(overlaps,columns=['family','train','val','test','test_flights','W_seen_in_train_or_val']),'flight_overlap')
save(pd.DataFrame([[x,y,len(testhash[x]&testhash[y])] for x,y in combinations(testhash,2)],columns=['x','y','shared_W_hash_count']),'between_test_sets')
print('Repeated keys',len(rep),'E8 only rows',len(data),'event checks',len(checks),'largest deviation',checks.max_abs_diff.max())
print(checks.groupby('method')[['first_fraction','no_healthy_alarm','clean_by_half']].mean())
print(score.groupby(['method','phase'])['mean'].mean())
# E4: retain only the event fields consistent with the budget-specific hour of detection.
trend=pd.read_csv(G/'E4_hetero_trend/e4_trend_units.csv')
assert (trend.by10==trend.hours.le(10)).all()
assert (trend.clean10==(trend.hours.le(10)&trend.alarms_h.eq(0))).all()
print('E4 original by10>by20',int((trend.by10>trend.by20).sum()),'by20 inconsistent with hours',int((trend.by20!=trend.hours.le(20)).sum()))
trend['by20_from_hours']=trend.hours.le(20).astype(int)
save(trend[key+['budget_fp100','thr','alarms_h','fp100','hours','clean10','by10','by20','by20_from_hours']],'E4_event_check')
