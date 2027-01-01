"""Documented grid and operating tags, assessed separately. Do not correct times or labels."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path('runs/field_evidence02')
D=Path('reports/field_evidence02')
p=pd.read_csv(R/'platform_intervals.csv',parse_dates=['start','end'])
assert len(p)==14 and (p.end>p.start).all()
rows=[];priority=[];incident=[]
for tag in ('original','other'):
    d=pd.read_csv(R/(tag+'_review.csv'),parse_dates=['start','score_start','stop_exclusive'])
    # Grid intervals refer to controller operation, imported annotations to an operator-selected interval.
    full=(d.start.to_numpy()[:,None]>=p.start.to_numpy())&(d.stop_exclusive.to_numpy()[:,None]<=p.end.to_numpy())
    overlap=(d.score_start.to_numpy()[:,None]<p.end.to_numpy())&(d.stop_exclusive.to_numpy()[:,None]>p.start.to_numpy())
    grid=full[:,p.kind=='grid'].any(1)
    missing=~d.clock_match
    for kind,m in [('grid_full',grid),('grid_full_and_report_not_full',grid&missing),
                   ('neither_full',~grid&missing),('stop_tag_overlap',overlap[:,p.kind=='stop_tag'].any(1)),
                   ('start_tag_overlap',overlap[:,p.kind=='start_tag'].any(1)),
                   ('parallel_tag_overlap',overlap[:,p.kind=='parallel_tag'].any(1)),
                   ('oil_tag_overlap',overlap[:,p.kind=='oil_tag'].any(1))]:
        v=d[m]
        rows.append([tag,kind,len(v),v.segment.nunique(),v.active.sum(),v.score_exceed.sum(),(v.active&v.score_exceed).sum()])
    d['grid_full']=grid
    d['stop_tag']=overlap[:,p.kind=='stop_tag'].any(1)
    d['start_tag']=overlap[:,p.kind=='start_tag'].any(1)
    d['review_type']=np.where(d.filter_proxy,'filter',np.where(d.score_exceed,'model','other'))
    priority.append(d[d.score_exceed|d.filter_proxy|d.filter_history|d.active])
    for no in range(1,31):
        v=d[d.segment==no]
        incident.append([tag,no,len(v),v.grid_full.sum(),(~v.grid_full&~v.clock_match).sum(),
                        (~v.grid_full&~v.clock_match&v.score_exceed).sum(),v.stop_tag.sum()])
    print(tag,'exceed overlapping grid stops',d[d.stop_tag&d.score_exceed].segment.tolist())
pd.DataFrame(rows,columns='clock record windows segments active exceed active_exceed'.split()).to_csv(D/'platform.csv',index=False)
pd.DataFrame(incident,columns='clock segment n grid_full neither_full unresolved_exceed stop_tag'.split()).to_csv(R/'grid.csv',index=False)
z=pd.concat(priority).sort_values('start')
assert len(z)==1120 and z.score_exceed.sum()==111
z.to_csv(R/'priority.csv',index=False)
print((D/'platform.csv').read_text())
