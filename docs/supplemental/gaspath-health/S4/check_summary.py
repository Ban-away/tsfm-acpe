"""只使用本目录汇总文件，校验计划指纹、组别、对照差及监测统计。"""
from pathlib import Path
import math, csv, hashlib
P=Path(__file__).resolve().parent
def read(name):
    with (P/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert rows and all('nan' not in row.values() for row in rows)
    return rows
def sha(f):
    return hashlib.sha256((P/f).read_bytes()).hexdigest()
for name in ['plan','addendum','holdout','files']:
    for row in (P/(name+'.sha256')).read_text().splitlines():
        h,f=row.split()
        assert sha(Path(f).name)==h, f
def close(x,y,tol=2e-6):
    assert math.isclose(float(x),float(y),abs_tol=tol),(x,y)
def pairs(data,comparison,is_past=False):
    a=read(data)
    def key(r):
        if not is_past:
            return r['group'],r['model']
        return 'physical' if r['model']=='physical' else r['group']+'_'+r['model']
    m={key(r):r for r in a}
    assert len(m)==len(a)
    for r in a:
        assert (int(r['events']),int(r['segments']))=={
            '32':(200,23),'extra':(25,3),'past':(73,5),'96':(60,18),
            'past96':(32,5),'oper':(32,5)}[r['group']]
    seen=set()
    for r in read(comparison):
        t=r['target']
        i,j=[x if is_past else (r['group'],x) for x in (r['model'],r['versus'])]
        assert (i,j,t) not in seen
        seen.add((i,j,t))
        base=float(m[j][t])
        diff=float(m[i][t])-base
        close(r['delta'],diff)
        close(r['change_pct'],100*diff/base,1.e-5)
        assert 0<=int(r['wins'])<=int(r['segments'])==int(m[j]['segments'])
    print(data,len(m),len(seen))
pairs('all_mae','all_paired')
pairs('past96','past96_paired',True)
def index(a):
    return a['model'],a['pattern'],a['signal']
a={index(r):r for r in read('all_stress') if r['calibration']=='run'}
b={index(r):r for r in read('roc')}
n=0
for r in read('rescale'):
    if r['scale']!='median':continue
    for k in ['background','response','new_response']:
        close(r[k],a[index(r)][k])
    close(r['partial'],b[index(r)]['mean_sensitivity_bg0to05'])
    n+=1
assert n==72
for r in read('invariance'):
    close(r['mean_abs_last'],{'persistent':0,'during':1}[r['offset']])
assert all(int(x['any_segment_boundary'])==0 for x in read('validity'))
print('OK')
