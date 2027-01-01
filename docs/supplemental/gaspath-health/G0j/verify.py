"""Offline audit with Python standard library only. No access to field data."""
from pathlib import Path
from math import isclose, isfinite
import json, csv, io, sys

base = Path(__file__).resolve().parent
old = json.loads((base.parent/'G0i'/'report.json').read_text(encoding='utf8'))
new = json.loads((base/'report.json').read_text(encoding='utf8'))
T = 'parallel_pre'
assert __debug__
def eq(x,y):
    assert isclose(x,y,abs_tol=1e-8,rel_tol=0),(x,y)

def trip(x,y):
    assert len(x)==len(y)==3
    for i,j in zip(x,y):
        eq(i,j)

rows=[]
def export(kind,name,ch,items):
    for k,x in items.items():
        if isinstance(x,list):
            assert len(x)==3 and all(map(isfinite,x)) and x[1]<=x[2]
            rows.append((cut,clock,kind,name,ch,k,*x))

for key,value in new['checks'].items():
    if not key.endswith('_n'):
        assert new['checks'][key+'_n']>0 and 0<=value<1e-8
for cut in ('1e-10','1e-06'):
    data = new[cut]
    decisions = []
    for clock in ('original','other'):
        a = data[clock]
        ref = old[cut][clock]
        assert (a['groups'],a['windows']) == (ref['groups'],ref['windows'])
        assert all(q['net'] for q in ref['verdict'].values())
        m,c = a['models'],a['contrasts']
        assert set(c)==set(ref['contrasts']) and set(m)==set(ref['models'])-{'tail'}
        for kind,items in [('models',m),('contrasts',c)]:
            for name,series in items.items():
                for ch,x in series.items():
                    export(kind,name,ch,x)
                    eq(x['fine'][0]+x['slow'][0],x['N'][0])
                    trip(x['N'],ref[kind][name][ch]['N'])
                    if kind=='models':
                        trip(x['mae'],ref[kind][name][ch]['mae'])
                        for k in ('fine','slow'):
                            for key in (k,'last_'+k):
                                assert abs(x[key][0])<=x['magnitude_'+k][0]+1e-8
                    else:
                        trip(x['G'],ref[kind][name][ch]['G'])
                        for k in x:
                            if k!='G':
                                eq(x[k][0],m[T][ch][k][0]-m[name][ch][k][0])
                    if ch=='joint':
                        for k in ('fine','slow','N'):
                            eq(x[k][0],sum(series[j][k][0]/u for j,u in
                              zip(('speed','pressure','temp'),(20,5,1)))/3)
        iv,sd={k:0 for k in ('fine','slow')},{k:0 for k in ('fine','slow')}
        for fam in ('tcn','rand'):
            for k in ('fine','slow'):
                xs=[c[fam+s]['temp'][k] for s in ('_ensemble','_mean')]
                ts=[c[fam+str(i)]['temp'][k][0] for i in (42,123,789)]
                eq(xs[1][0],sum(ts)/3)
                pos=sum(t>0 for t in ts)
                good=sum(x[0]>0 and x[1]>0 for x in xs)
                assert a['verdict'][fam][k]==dict(positive_seeds=pos,positive_intervals=good)
                iv[k]+=good
                sd[k]+=pos
                decisions.append(pos==3 and good==2)
        print(cut,clock,'intervals per branch out of 4',iv,'positive seeds out of 6',sd)
    assert data['pass']==all(decisions)
    clock='matched'
    movement=data['movement']
    assert movement['shared']==29
    for name,series in movement['contrasts'].items():
        for ch,x in series.items():
            export('movement',name,ch,x)
            eq(x['fine_ms'][0]+x['slow_ms'][0]+x['cross'][0],x['total_ms'][0])
            eq(x['fine_change'][0]+x['slow_change'][0],x['N_change'][0])
            assert x['same']+x['opposite']+x['zero']==29
            orig=old[cut]['clock_change']['contrasts'][name][ch]['N']
            trip(x['N_change'],[orig['matched'],*orig['matched_ci']])
assert new['advance']==all(new[k]['pass'] for k in ('1e-10','1e-06'))
out=io.StringIO()
w=csv.writer(out,lineterminator='\n')
w.writerow(('cut','clock','source','model','channel','measure','estimate','lo95','hi95'))
w.writerows(rows)
result=base/'estimates.csv'
if sys.argv[1:]==['--export']:
    result.write_bytes(out.getvalue().encode('utf8'))
assert out.getvalue()==result.read_text(encoding='utf8')
print('rows',len(rows),'advance',new['advance'])
