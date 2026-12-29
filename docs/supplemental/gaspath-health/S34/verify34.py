"""Cross-check manuscript inputs against released aggregates, without the telemetry."""
from pathlib import Path
import csv
D=Path(__file__).parent
def table(k):
    with (D/(k+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def row(name,**keys):
    a=[r for r in table(name) if all(r[k]==v if isinstance(v,str) else float(r[k])==v for k,v in keys.items())]
    assert len(a)==1,(name,keys)
    return a[0]
def check(r,**keys):
    for k,v in keys.items():
        assert abs(float(r[k])-v)<5.0001e-5,(k,v,r[k])
for q,(n,g) in enumerate([(9100,28),(7945,17),(17899,30),(17922,30)]):
    check(row('coverage',phase=q),usable=n,groups=g)
check(row('inputcheck'),shift=0,yerr=0,perr=0,min_gap=160)
for c in [0,1]:
    a=row('gpu'+str(c))
    assert int(a['windows'])==52866 and max(float(a[k]) for k in ['native_long','native_short','isolation','oldcheck'])<.001
    assert float(a['shift'])>0
scores={}
for a in table('memory'):
    key=a['phase'],a['subset'],a['method']
    assert key not in scores
    scores[key]=float(a['mae'])
    if a['subset']=='all':
        assert int(a['samples'])==int(row('coverage',phase=a['phase'])['usable'])
for a in table('memory_diff'):
    idx=a['phase'],a['subset']
    delta=scores[idx+(a['method'],)]-scores[idx+(a['control'],)]
    assert abs(delta-float(a['delta']))<2e-9
    assert float(a['high'])>=float(a['low'])
for a in table('forward'):
    assert abs((float(a['first'])+float(a['second']))/2-float(a['mean']))<2e-9
for a in table('sensitivity'):
    ref=row('sensitivity',factor=a['factor'],method='prior',phase=a['phase'])
    assert abs(float(a['mae'])-float(ref['mae'])-float(a['delta']))<2e-9
check(row('mech_pair',scope='thermal',factor=1,subset='all',model='prior_joint'),pairs=7998,temp_absdiff=.33669,base_mae=.30325,mae=.30379)
for q,value in enumerate([.002564,.003061,.001275],2):
    a=row('mech_sign',phase=q,base='prior',subset='all')
    check(a,derivative=value)
    b=row('mech_effect',phase=q,subset='all',model='prior_joint')
    assert abs(float(a['full'])-float(b['delta']))<1e-8
    for frac,k in [(.1,'tenth'),(.25,'quarter'),(.5,'half'),(1,'full')]:
        assert float(a[k])>=float(a['derivative'])*frac-1e-8
for a in table('margin'):
    assert abs(sum(float(a[k]) for k in ['background','unreachable','limited','success'])-1)<1e-8
    assert abs(float(a['success'])+float(a['limited'])-float(a['upper']))<1e-8
    assert float(a['both'])<=float(a['both_upper'])<=float(a['upper'])
    if float(a['amplitude'])<=1:
        for i,k in [('success','response'),('background','background'),('both','both')]:
            b=row('accum_summary',method=a['method'],rule='calibrated',amp=a['amplitude'],metric=k)
            assert abs(float(a[i])-float(b['point']))<1e-8
check(row('margin',method='level',amplitude=.5),upper=.1453,success=.1302)
check(row('margin',method='matched',amplitude=1),limited=.2227,success=.5571)
check(row('accum_hold',length=112,method='dual'),starts=53,groups=18,final=.49994)
for k in ['accum_curve','accum_path']:
    assert max(abs(float(a['max_difference'])) for a in table(k))<1e-8
for k in ['accum_check','margin_check']:
    assert max(abs(float(a['error'])) for a in table(k))<1e-8
for path in D.glob('*.csv'):
    rows=table(path.stem)
    assert rows and all(v and v.lower() not in ('nan','+inf','-inf','inf') for r in rows for v in r.values()),path
print('S34 OK',len(table('forward')),'methods,',len(scores),'performance rows,',len(table('memory_diff')),'contrasts,',len(list(D.glob('*.csv'))),'tables')
