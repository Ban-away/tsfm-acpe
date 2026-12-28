"""Aggregate-only S33 checks. Run with Python 3, no project data required."""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
def table(key):
    with (D/(key+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def get(key,**f):
    rows=[row for row in table(key) if all(row[k]==v if isinstance(v,str) else float(row[k])==v for k,v in f.items())]
    assert len(rows)==1,(key,f,len(rows))
    return rows[0]
def check(row,**f):
    for k,v in f.items():
        assert abs(float(row[k])-v)<5.0001e-5,(k,row[k],v)
tr=[r for i in '01' for r in table('train'+i)]
te=[r for i in '01' for r in table('locked'+i)]
target={f'{m}{l}_{s}' for m in ['inside','sym','drive','outside','small','rinside','routside'] for l in [1,3] for s in [42,123,789]}
assert len(tr)==len(te)==42 and target=={r['trial'] for r in tr}=={r['trial'] for r in te}
assert all(float(r['zero'])<2e-5 and float(r['max_shift'])<=.40001 for r in tr)
assert max(float(r[x]) for x in ('tail','reproduction') for r in te)<.0005
for i in '01':
    c=get('cache'+i)
    assert int(c['windows'])==53752 and float(c['prior'])<.001 and float(c['tail'])<.0005
    assert float(get('reflect'+i)['sign_error'])<.0005
check(get('alignment'),halfhours=18081,duplicate_candidates=1,max_input_diff=0,max_output_diff=0)
check(get('third'),groups=30,moving=2143,up=1099,down=1044)
check(get('match_support',phase=2,scheme='trajectory'),rise=887,fall=2321,pairs=111,runs=14)
check(get('match_response',phase=2,scheme='trajectory',metric='vs_speed',variable='outlet'),pairs=93,runs=13,up=6.7828,down=5.5196,low=-.9264,high=3.5482)
check(get('match_time',window='all',quantity='temperature'),up=1.6435,down=1.7514,low=-.3129,high=.1305)
key={}
for r in table('comparison'):
    k=r['phase'],r['subset'],r['method']
    assert k not in key
    key[k]=float(r['mae'])
for r in table('comparison_diff'):
    idx=r['phase'],r['subset']
    d=key[(*idx,r['method'])]-key[(*idx,r['control'])]
    assert abs(d-float(r['delta']))<2e-9 and float(r['low'])<=float(r['high'])
base={(r['phase'],r['subset'],r['method']):float(r['mae']) for r in table('linear')}
for r in table('internal'):
    k=r['phase'],r['subset'],r['method']
    if k in base:
        assert abs(float(r['mae'])-base[k])<1e-7
    if k in key:
        assert abs(float(r['mae'])-key[k])<1e-7
    else:
        assert k in base and k[2].split('_')[0] in ('pooled','asym','separate')
for m,values in dict(filter=[.2395,.2269,.2293],prior=[.2368,.2245,.2273],outside1=[.2389,.2268,.2290],
                     sym1=[.2432,.2292,.2304],inside1=[.2419,.2286,.2308],inside3=[.2430,.2294,.2315]).items():
    for phase,val in enumerate(values,2):
        check(get('comparison',phase=phase,subset='all',method=m),samples=18081,groups=30,mae=val)
for m,values in dict(filter=[.2899,.2390,.2801],prior=[.3069,.2545,.2854],odd=[.3051,.2456,.2813],
                     prior_smooth=[.2938,.2398,.2795]).items():
    for phase,val in enumerate(values,2):
        check(get('comparison',phase=phase,subset='up',method=m),mae=val)
check(get('slow_scope',ramp_h=24),length=34,cal_runs=12,cal_starts=85,post_runs=25,post_starts=205)
for amp,local,level in [(.5,.6729,.5848),(1,.8483,.7296),(2,.9679,.9206)]:
    check(get('slow_rank_pair',method='matched',control='level',amplitude=amp),area=local,control_area=level)
for m,rule,bg,s in [('matched','episode',.1825,.5571),('level','episode',.1265,.3183),
                    ('matched','shared',.1026,.2013),('level','shared',.2299,.3569)]:
    check(get('slow_replay',method=m,amp=1,ramp_h=24,rule=rule),background=bg,response=s)
check(get('threshold_diff',method='matched',control='level',amplitude=1,metric='response'),
      point=.2388,omit_min=.0533,omit_max=.2990,joint_low=-.0869,joint_high=.3937)
for r in table('threshold'):
    src=get('slow_replay',method=r['method'],amp=float(r['amplitude']),ramp_h=24,rule='episode')
    assert abs(float(src[r['metric']])-float(r['point']))<1e-8
for path in D.glob('*.csv'):
    rows=table(path.stem)
    assert rows and all(v and v.lower() not in ('nan','+inf','-inf','inf') for r in rows for v in r.values()),path
print('S33 OK:',len(tr),'trials,',len(key),'estimates,',len(table('comparison_diff')),'paired contrasts,',len(list(D.glob('*.csv'))),'tables')
