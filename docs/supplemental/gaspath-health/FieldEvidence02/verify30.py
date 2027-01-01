"""Verify all fixed triggers and clocks. Imports only de-identified snapshots inside the private root."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
R=Path('runs/field_evidence02')
D=Path('reports/field_evidence02')
A=Path('runs/s46_codex')
S=Path('runs/s55_codex')
q=pd.read_csv(R/'clock_map.csv',parse_dates=['start','stop'])
p=pd.read_csv(R/'cue_check.csv',parse_dates=['time'])
assert q.stop.is_monotonic_increasing and (q.start.fillna(q.stop)==p.time).all()
assert (p.time==q.start).sum()==34 and (p.time==q.stop).sum()==1
assert json.loads((R/'db_check.json').read_text())['both_clocks_checked']
report=[]
channels=[]
allseg=pd.read_csv(R/'segments.csv')
alltags=[]
for ix,tag in enumerate(('original','other')):
    d=pd.read_csv(R/(tag+'_review.csv'),parse_dates=['start','score_start','stop_exclusive'])
    assert (d.start+pd.Timedelta(seconds=320)==d.score_start).all()
    assert (d.score_start+pd.Timedelta(seconds=480)==d.stop_exclusive).all()
    a=d.start.to_numpy()[:,None]>=q.start.to_numpy()
    b=d.stop_exclusive.to_numpy()[:,None]<=q.stop.to_numpy()
    inside=a&b
    assert (inside.sum(1)<=1).all()
    match=inside.any(1)
    d['cycle']=np.where(match,inside.argmax(1)+1,0)
    d['clock_match']=match
    # Stop instants are bookkeeping times, never used as health labels.
    stop=q.stop.to_numpy()
    nstop=((d.score_start.to_numpy()[:,None]<=stop)&(stop<d.stop_exclusive.to_numpy()[:,None])).any(1)
    for lab,sel in [('inside',match),('unresolved',~match),('documented_stop_in_observation',nstop)]:
        v=d[sel]
        report.append([tag,lab,len(v),v.segment.nunique(),v.active.sum(),v.score_exceed.sum(),
                       (v.score_exceed&v.active).sum(),v.filter_proxy.sum()])
    source=np.load(S/(tag+'.npz'))
    idx=source['phase']==2
    v=source['blocks_parallel_pre'][idx]
    # Verify from 30 block sums and the original printed joint limits.
    cuts=pd.read_csv('reports/s55_codex/limits.csv').set_index('model').loc['parallel_pre',['boundN','boundP','boundT']].values.astype(float)
    pred=abs(v.sum(1))>(cuts*30)
    assert np.array_equal(pred,d[['exceed_N','exceed_P','exceed_T']].values)
    assert np.array_equal(pred.any(1),d.score_exceed)
    assert (d.doc_heading_in_score==False).all()
    for s in range(1,31):
        idx=d.segment==s;u=d[idx]
        assert u.clock_match.sum()==0 or u[u.clock_match].cycle.nunique()==1
        r=(allseg.clock==tag)&(allseg.segment==s)
        for k,v0 in {'unresolved':(~u.clock_match).sum(),'missing_alert':(~u.clock_match&u.score_exceed).sum(),
                     'cycle':u.cycle.max()}.items():
            allseg.loc[r,k]=int(v0)
    # Two separate worklists. The one sent to an adjudicator must not contain model outputs.
    d.to_csv(R/(tag+'_review.csv'),index=False)
    alltags.append(set(d[d.score_exceed].segment))
    for lab,sel in [('all',np.ones(len(d),bool)),('exceed',d.score_exceed),('active_exceed',d.score_exceed&d.active),
                    ('no_exceed',~d.score_exceed),('review',d.filter_proxy)]:
        h=d[sel]
        # Manual source review concluded that no independently adjudicated status labels are available.
        # These are denominators for retrieval, not a confusion matrix.
        channels.append([tag,lab,len(h),h.segment.nunique(),int(h.clock_match.sum())])
allseg.to_csv(R/'segment_audit.csv',index=False)
pd.DataFrame(report,columns='clock status windows segments active exceed active_exceed filter_score'.split()).to_csv(D/'clock_audit.csv',index=False)
pd.DataFrame(channels,columns='clock set total segments contained'.split()).to_csv(D/'retrieval.csv',index=False)
print('segments with at least one exceedance across clocks',len(set.union(*alltags)))
print((D/'clock_audit.csv').read_text())
for k in ('min','sec'):
 q=json.loads((R/(k+'_counts.json')).read_text())
 n=q.pop('rows');print(k,n,len(q));assert all(int(v)==0 for v in q.values())
print('verified')
