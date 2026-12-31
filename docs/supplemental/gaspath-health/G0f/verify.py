"""Check aggregate contrasts, gate decisions, replay and external realization identities."""
import json
from pathlib import Path
from identity import calculate

root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text(encoding='utf8'))


def equal(x,y):
    assert abs(x-y)<1.e-10,(x,y)


def run():
    assert __debug__
    a=read('report.json')
    b=read('attribution.json')
    c=read('../G0e/parts.json')
    assert b['max_gap']<1e-10 and b['checks']==60
    assert a['audit']['central']<1e-6
    for field in ['replay_shared','replay_head','replay_physical','observed_temperature','future','orthogonal','qr']:
        assert a['audit'][field]<1e-7
    expected=True
    for key in ['first96','active480','all480']:
        row=a[key]
        d=b[key]
        m=row['mae']
        assert (row['segments'],row['windows'])==((21,210) if key=='active480' else (27,8719))
        for name in ('head','shared'):equal(m[name],c[key]['mae'][name])
        for name in ('with_head','no_head'):
            op=row[name]
            ctr=op['contrast']
            equal(m[name+'_base'],ctr['ref'])
            equal(m[name+'_plus'],ctr['alt'])
            for comp,base in [('contrast',name+'_base'),('vs_shared','shared'),('vs_head','head')]:
                o=op[comp]
                equal(o['delta'],m[name+'_plus']-m[base])
                equal(o['gain'],1-m[name+'_plus']/m[base])
            assert sum(t<0 for t in op['fold_delta'])==ctr['folds']
            equal(op['innovation_rms']/op['raw_rms'],op['held_ratio'])
            equal(sum(d[name][k][0] for k in ('opposite','excess','effective')),ctr['delta'])
            equal(d[name]['opposite'][0],op['wrong_loss'])
            equal(d[name]['effective'][0],op['effective_change'])
            assert op['favorable']==(ctr['gain']>=.03 and ctr['high']<0 and ctr['folds']>=3)
        equal(d['head_interaction'][0],row['with_head']['contrast']['delta']-row['no_head']['contrast']['delta'])
        equal(d['head_interaction'][0],d['head_minus_no_head_augmented'][0]-d['head_minus_no_head_control'][0])
        passed=(row['with_head']['favorable'] and m['with_head_plus']<=min(m['head'],m['shared']))
        assert passed==row['pass_scope']
        if key!='all480':expected=expected and passed
        print(key, row['with_head']['contrast']['delta'],passed)
    assert expected==a['proceed']
    print('advance',expected)
    print(calculate())


if __name__=='__main__':run()
