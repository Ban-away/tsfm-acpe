"""Descriptive audit of uncovered windows. No inference, exclusion or clock realignment."""
from pathlib import Path
import pandas as pd
R=Path('runs/field_evidence02')
D=Path('reports/field_evidence02')
x=pd.read_csv(R/'priority.csv')
y=pd.read_csv(R/'segment_audit.csv')
p=pd.read_csv(R/'clock_map.csv')
rows=[]
for k in ('original','other'):
    a=x[(x.clock==k)&x.score_exceed&~x.clock_match&~x.grid_full].merge(
        y[['clock','segment','first','last_end']],on=['clock','segment'],validate='many_to_one')
    first=a.start.eq(a['first'])
    last=a.stop_exclusive.eq(a.last_end)
    def stop_count(left,right):
        return sum(((p.stop>=l)&(p.stop<r)).any() for l,r in zip(left,right))
    rows.append([k,len(a),a.segment.nunique(),a.active.sum(),first.sum(),last.sum(),(~(first|last)).sum(),
                 stop_count(a.start,a.score_start),stop_count(a.score_start,a.stop_exclusive)])
t=pd.DataFrame(rows,columns='clock uncovered_exceed segments active first last interior stop_in_history stop_in_score'.split())
t.to_csv(D/'boundaries.csv',index=False)
print(t.to_string(index=False))
