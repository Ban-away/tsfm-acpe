"""Verify the published aggregates against S54. Standard library, no private files."""
import csv
import io
import json
import math
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
d = json.loads((D/'report.json').read_text(encoding='utf8'))
T = 'parallel_pre'
rows = []
n = 0


def same(a, b):
    if not math.isclose(a, b, abs_tol=1e-8, rel_tol=0):
        raise ValueError((a, b))


def emit(cut, clock, kind, name, ch, obj, metrics):
    for key in metrics:
        point, low, high = obj[key]
        assert low <= high and all(map(math.isfinite, (point, low, high)))
        rows.append((cut, clock, kind, name, ch, key, point, low, high))


assert __debug__
for k, v in d['checks'].items():
    if not k.endswith('_n'):
        assert d['checks'][k+'_n'] > 0 and 0 <= v < 1e-8
for cut in ('1e-10', '1e-06'):
    part = d[cut]
    passed = []
    for clock in ('original', 'other'):
        a = part[clock]
        m, c = a['models'], a['contrasts']
        assert (a['windows'], a['groups']) == ((533,30) if clock == 'original' else (504,29))
        for model, data in m.items():
            for ch, x in data.items():
                emit(cut, clock, 'model', model, ch, x, x.keys())
                if model == 'tail':
                    continue
                same(x['P'][0]+x['N'][0], m['tail'][ch]['mae'][0]-x['mae'][0])
                same(x['N'][0], (x['Nfirst'][0]+x['Nlast'][0])/2)
                if model == T:
                    continue
                q = c[model][ch]
                emit(cut, clock, 'contrast', model, ch, q, ('G','P','N','H','Nfirst','Nlast'))
                same(q['G'][0], x['mae'][0]-m[T][ch]['mae'][0])
                for key in ('P','N','Nfirst','Nlast'):
                    same(q[key][0], m[T][ch][key][0]-x[key][0])
                same(q['P'][0]+q['N'][0], q['G'][0])
                same(q['H'][0], q['N'][0]-q['G'][0]/2)
                same(q['varP']+q['varN'], 1)
                if ch == 'joint':
                    same(sum(q['cov_fractions']['G']), 1)
                    for k in ('P','N','G'):
                        same(q[k][0], sum(c[model][j][k][0]/u for j,u in
                             zip(('speed','pressure','temp'),(20,5,1)))/3)
        for file in ('effects', 'path'):
            with (D.parent/'S54'/(file+'.csv')).open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    b = r['control']
                    if r['clock']!=clock or r['condition']!='active480' or b not in m:
                        continue
                    ch = r.get('channel','joint')
                    same(m[T][ch]['mae'][0],float(r['pretrained']))
                    same(m[b][ch]['mae'][0],float(r['baseline']))
                    if b in c:
                        q = c[b][ch]
                        same(q['reduction'],float(r['reduction']))
                        same(q['improved'],int(r['lower']))
                        for v,k in zip(q['G'],('delta','hi','lo')):
                            same(v,-float(r[k]))
                    n += 1
        for family in ('tcn','rand'):
            seeds = [c[family+str(i)]['joint'] for i in (42,123,789)]
            summaries = [c[family+'_'+s]['joint'] for s in ('ensemble','mean')]
            net = all(x['G'][0]>0 for x in seeds) and all(
                x['G'][1]>0 and x['reduction']>=.03 for x in summaries)
            major = net and m[T]['joint']['N'][1]>0 and all(
                x['H'][0]>0 for x in seeds) and all(x['H'][1]>0 for x in summaries)
            assert a['verdict'][family] == dict(net=net,major=major)
            passed.append(major)
    assert all(passed) == part['major']
    for model, change in part['clock_change']['contrasts'].items():
        for ch, terms in change.items():
            for key, vals in terms.items():
                same(vals['matched']+vals['composition'],vals['total'])
                same(vals['total'],part['other']['contrasts'][model][ch][key][0]
                     -part['original']['contrasts'][model][ch][key][0])
assert n == 176 and d['stable'] == (d['1e-10']['major']==d['1e-06']['major'])
out = io.StringIO()
w = csv.writer(out,lineterminator='\n')
w.writerow(('cut','clock','kind','name','channel','metric','estimate','lo95','hi95'))
w.writerows(rows)
p = D/'estimates.csv'
if sys.argv[1:] == ['--export']:
    p.write_bytes(out.getvalue().encode())
assert p.read_text(encoding='utf8') == out.getvalue()
print(n, 'S54 rows incl. both cutoffs;', len(rows),'estimates; primary major:',d['1e-10']['major'])
