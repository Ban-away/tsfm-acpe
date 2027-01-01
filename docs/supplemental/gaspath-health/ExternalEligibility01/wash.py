"""Run: python wash.py /path/to/MAGNE/data. Reads no model files.
The input directory may contain the four split files directly or under splits/.
See wash_protocol.md. Source and attribution in README.md and inputs.csv.
"""
import csv
import json
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

assert __debug__
root=Path(sys.argv[1])
here=Path(__file__).resolve().parent
files={}
for rec in csv.DictReader((here/'inputs.csv').open(encoding='utf8')):
    path=Path(rec['path'])
    f=root/path.relative_to('data')
    if not f.exists() and path.parent.name=='splits':
        f=root/path.name
    assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['sha256']
    files[f.name]=f
assert len(files)==7
I,E,A,B,T,W='installation_id physical_engine_id aircraft_id engine_position observation_datetime wash_datetime'.split()
F,Y='ZPCN12','ZT49'
d=pd.read_csv(files['observations.csv'],usecols=[I,E,A,B,T,F,Y],parse_dates=[T])
w=pd.read_csv(files['wash_events.csv'],usecols=[I,E,W],parse_dates=[W])
assert len(d)==33459 and len(w)==412
assert not d[[I,E,A,B,T]].isna().any().any() and not w.isna().any().any()
assert not any(d.duplicated(key).any() for key in ([I,T],[E,T],[A,T,B]))
assert not w.duplicated([I,W]).any() and (w[W].dt.normalize()==w[W]).all()
link=d[[I,E,A,B]].drop_duplicates()
assert link[I].is_unique
ev=w.merge(link,on=[I,E],validate='many_to_one')
assert len(ev)==len(w)
ev=ev.sort_values([W,A,I])
day=pd.Timedelta(days=1)
ev['multi']=ev.duplicated([A,W],False)
lo=d.groupby(I)[T].min()
hi=d.groupby(I)[T].max()
qc=dict(n_obs=len(d),n_engine=d[E].nunique(),n_install=d[I].nunique(),n_aircraft=d[A].nunique(),
        n_distinct_wash_times=ev[W].nunique(),n_wash=len(ev),engines_washed=w[E].nunique(),
        n_wash_installations=w[I].nunique(),n_wash_inside=int(((ev[W]>ev[I].map(lo))&(ev[W]<ev[I].map(hi))).sum()),
        n_missing_temp=int(d[Y].isna().sum()),n_missing_fan=int(d[F].isna().sum()),
        n_bad_temp=int((~np.isfinite(d[Y])).sum()),n_bad_fan=int(((~np.isfinite(d[F]))|(d[F]<=0)).sum()),
        median_gap_s=float(d.sort_values(T).groupby(I)[T].diff().dt.total_seconds().median()),
        n_joint_times=int(d.duplicated([A,T]).sum()),n_wash_both_rows=int(ev.multi.sum()))
assert ev.groupby([A,W]).size().max()==2
single=ev[~ev.multi]
qc.update(single=len(single),single_engine=single[E].nunique(),single_aircraft=single[A].nunique())
test=[]
fold_checks=[]
for ix in range(1,5):
    fold=json.loads(files[f'fold_{ix}.json'].read_text(encoding='utf8'))
    learn,val,outer,hold=map(lambda name:set(fold[name]),['fit','validation','outer_train','test'])
    assert not learn&val and not outer&hold
    assert outer==learn|val and outer|hold==set(d[E])
    test+=list(hold)
    fold_checks.append(dict(fold=ix,fit=len(learn),val=len(val),test=len(hold),
        shared_aircraft=len(set(d.loc[d[E].isin(outer),A])&set(d.loc[d[E].isin(hold),A]))))
assert Counter(test)==Counter(set(d[E]))
qc['splits']=fold_checks

def matching(pre,post):
    if min(len(pre),len(post))<3:return []
    before=pre[[F,F+'_ref']].to_numpy(float)
    after=post[[F,F+'_ref']].to_numpy(float)
    diff=2*np.abs(before[:,None,:]-after)/(before[:,None,:]+after)
    good=(diff<=.01).all(axis=2)
    cost=(diff**2).sum(axis=2)
    # Penalize a forbidden edge more than all allowed edges together.
    ind,jnd=linear_sum_assignment(np.where(good,cost,1.+min(good.shape)*.0002))
    return [(pre.index[k],post.index[l]) for k,l in zip(ind,jnd) if good[k,l]]

inc=d[np.isfinite(d[Y])&np.isfinite(d[F])&(d[F]>0)]
pair=inc.merge(inc,on=[A,T],suffixes=('','_ref'))
pair=pair[(pair[E]!=pair[E+'_ref'])&(pair[B]!=pair[B+'_ref'])].sort_values([T,E])
report=Counter()
seen=set()
events=[]
for rec in single.to_dict('records'):
    date,air,inst,engine=rec[W],rec[A],rec[I],rec[E]
    low,high=date-7*day,date+8*day
    if ((ev[A]==air)&(ev[W]>=low)&(ev[W]<high)).sum()!=1:
        report['other_wash']+=1
        continue
    sub=pair[(pair[I]==inst)&(pair[T]>=low)&(pair[T]<high)&
             ((pair[T]<date)|(pair[T]>=date+day))]
    choices=[]
    time_ok=False
    for _,part in sub.groupby(I+'_ref'):
        available=part[[((row[E],row[T]) not in seen and
                        (row[E+'_ref'],row[T]) not in seen) for _,row in part.iterrows()]]
        pre,post=available[available[T]<date],available[available[T]>=date+day]
        if min(len(pre),len(post))<3:continue
        time_ok=True
        matches=matching(pre,post)
        if len(matches)>=3:choices.append((part[E+'_ref'].iloc[0],matches))
    if not time_ok:
        report['short_or_no_pair']+=1
        continue
    if len(choices)!=1:
        report['no_speed_match' if not choices else 'multiple_controls']+=1
        continue
    control,matches=choices[0]
    diffs=[]
    for l,r in matches:
        for idx in (l,r):
            for unit in (engine,control):
                key=(unit,pair.at[idx,T])
                assert key not in seen
                seen.add(key)
        diff=(pair.at[r,Y]-pair.at[r,Y+'_ref'])-(pair.at[l,Y]-pair.at[l,Y+'_ref'])
        diffs.append(float(diff))
    report['accepted']+=1
    events.append((set(['A'+air,'E'+engine,'E'+control]),float(np.median(diffs)),len(diffs)))
assert sum(report.values())==len(single)
components=[]
for ids,score,n in events:
    block,values=ids.copy(),[score]
    for keys,vals in components[:]:
        if block&keys:
            block.update(keys)
            values.extend(vals)
            components.remove((keys,vals))
    components.append((block,values))
groups=np.array([np.median(vals) for _,vals in components])
assert not any(x[0]&y[0] for i,x in enumerate(components) for y in components[:i])
assert len(seen)==4*sum(v[2] for v in events)
qc['disposition']=dict(report)
qc.update(n_pairs=sum(v[2] for v in events),n_components=len(groups),
          n_neg=int((groups<0).sum()),n_pos=int((groups>0).sum()),n_zero=int((groups==0).sum()),
          median=float(np.median(groups)) if len(groups) else None)
if len(groups)>1:
    jack=[float(np.median(np.delete(groups,j))) for j in range(len(groups))]
    qc['delete_one_range']=[min(jack),max(jack)]
assert len(groups)<10
print(json.dumps(qc,ensure_ascii=False))
(here/'wash_summary.json').write_text(json.dumps(qc,indent=2)+'\n',encoding='utf-8')
