"""Aggregate-only checks, no GPU, company data or packages required."""
from pathlib import Path
import math,csv
D=Path(__file__).parent
def read(k):
    with (D/(k+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def index(name,keys):
    rows=read(name)
    out={tuple(r[s] for s in keys.split()):r for r in rows}
    assert len(out)==len(rows)
    return out
def close(a,b):
    assert abs(float(a)-float(b))<2.e-8,(a,b)
assert [int(a['retained']) for a in read('quality')][-1]==1126400
counts=[(28,9100),(17,7945),(30,17899),(12,832)]
assert [(int(a['groups']),int(a['windows'])) for a in read('scope')]==counts
jobs=read('train0')+read('train1')
assert len(jobs)==len(set((a['model'],a['task'],a['seed']) for a in jobs))==30
for a in jobs:assert float(a['isolation'])<.001
for k in ('0','1'):
    a=read('pca'+k)[0]
    assert int(a['windows'])==35776 and float(a['isolation'])<.001 and float(a['leakage'])==0
    assert max(float(r['max_error']) for r in read('extra'+k))<.001
s=index('scores','method phase')
cross=index('crosscheck','method phase')
lim=index('limits','method')
assert len(s)==len(cross)==3*len(lim)==81
hits={(r['method'],r['phase'],r['budget']):r for r in read('probes') if float(r['multiplier'])==1}
for (k,p),r in s.items():
    c=cross[k,p]
    assert (int(r['groups']),int(r['windows']))==counts[int(p)]
    close(c['segment_T'],r['temperature'])
    close(c['segment_bg'],r['joint_bg'])
    close(c['pooled_bg'],int(c['alarms'])/int(c['n']))
    if p=='1':
        assert max(float(r[col]) for col in ['speed_bg','temperature_bg','pressure_bg','joint_bg'])<=.0100001
    assert float(r['joint_bg'])<=float(r['any_bg'])+1e-8
    for v in ['speed','pressure','temperature']:
        assert 0<=float(hits[k,p,'family'][v])<=1-float(r['joint_bg'])+1e-8
def score(k,p,m):
    v,t=m.split('_')
    if t=='mae':return float(s[k,p][v])
    if t=='bg':return float(s[k,p][m])
    return float(hits[k,p,{'joint':'family','hit':'channel'}[t]][v])
for r in read('pairs'):
    p=r['phase'];m=r['metric']
    close(score(r['method'],p,m)-score(r['control'],p,m),r['delta'])
    assert float(r['low'])<=float(r['high'])
z=index('mechanism','penalty sample method')
for r in read('mechanism_diff'):
    x=r['penalty'],r['sample']
    close(float(z[x+(r['method'],)]['mae'])-float(z[x+(r['control'],)]['mae']),r['delta'])
assert len(read('seeds'))==90 and len(read('probes'))==486
print('S35 OK: 30 fits, 27 configurations, 81 scores, 486 probes,',len(read('pairs')),'contrasts,',len(z),'mechanism rows')
