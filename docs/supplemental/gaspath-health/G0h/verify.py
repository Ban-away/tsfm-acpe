"""Public arithmetic checks, including the joint/temperature conversion and gate."""
import json,math
from pathlib import Path
names=('parallel_pre','rand42','rand123','rand789')
def near(x,y):
    assert math.isfinite(x) and math.isfinite(y) and abs(x-y)<1.e-9,(x,y)


def check(d):
    assert __debug__ and d['check_max']<1.e-8
    for m in names:
        a=d['checks'][m]
        assert a['driver']<.001 and a['replay']<.003 and a['cpu']<1.e-7
        assert 0<=a['dropped']<=120 and a['projection']<1.e-6
    for k in ('active480','first96'):
        x=d[k]
        ns=[6,5,6,4] if k=='active480' else [7,7,6,7]
        assert sum(ns)==x['segments'] and x['windows']==(210 if k=='active480' else 8719)
        def mean(v):
            assert len(v)==4
            return sum(i*b for i,b in zip(v,ns))/sum(ns)
        near(mean(x['fold_coverage']),x['coverage'])
        assert x['support']==(x['coverage']>=.5 and sum(y>=.5 for y in x['fold_coverage'])>=3)
        gain={}
        for m in names:
            u=x['models'][m]
            y=u['temperature']
            total=u['joint']
            for which in ('original','control','added'):
                near((u['speed']/20+u['pressure']/5+y[which])/3,total[which])
            for other in ('control','original'):
                for z in (y,total):
                    ctr=z['vs_'+other]
                    near(ctr['delta'],z['added']-z[other])
                    near(ctr['delta'],mean(ctr['folds']))
                    near(ctr['reduction'],-ctr['delta']/z[other])
                    assert ctr['improve']==sum(b<0 for b in ctr['folds'])
                for key in ('delta','folds','ci'):
                    u1,u2=[z['vs_'+other][key] for z in (y,total)]
                    if key=='delta':near(u1,3*u2)
                    else:
                        for l,r in zip(u1,u2):near(l,3*r)
            gain[m]=y['added']-y['control']
        h=x['interaction']
        for m in names[1:]:near(h[m]['delta'],gain[names[0]]-gain[m])
        near(h['average']['delta'],sum(h[m]['delta'] for m in names[1:])/3)
        for m in h:near(h[m]['delta'],mean(h[m]['folds']))
    early=d['first96']['models'][names[0]]['temperature']
    primary=d['active480']
    t=primary['models'][names[0]]['temperature']
    p=t['vs_control']
    h=primary['interaction']
    criteria=dict(coverage=primary['support'],gain=(t['added']<=.97*t['control']),
                  interval=p['ci'][1]<0,fold=sum(v<0 for v in p['folds'])>=3,
                  original=t['added']<=t['original'],safety=early['added']<=min(early['original'],early['control']),
                  specific=max(h[m]['delta'] for m in names[1:])<0 and h['average']['ci'][1]<0)
    assert criteria==d['criteria'] and all(criteria.values())==d['advance']
    print('Checked',criteria,'advance:',d['advance'])


if __name__=='__main__':check(json.loads(Path(__file__).with_name('report.json').read_text()))
