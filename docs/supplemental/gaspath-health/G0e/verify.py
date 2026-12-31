"""Offline audit of the published aggregates, no access to site data required."""
from pathlib import Path
import json
from tangent import synthetic

root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text(encoding='utf8'))


def close(a,b):
    assert abs(a-b)<1.e-10,(a,b)


def verify_parts(d,blocks,err):
    keys=['wrong','harmful_cross','effective','unneeded','tie']
    assert sum(d[k]['blocks'] for k in keys)==blocks
    close(sum(d[k]['rate'][0] for k in keys),1.)
    close(sum(d[k]['contrib'][0] for k in keys),err)
    close(d['net'][0],err)
    close(d['added'][0],err-d['effective']['contrib'][0])
    close(d['wrong_minus_cross'][0],d['wrong']['contrib'][0]-d['harmful_cross']['contrib'][0])
    for field in ('contrib','rate'):
        close(d['effective'][field][0],d['effective_direct'][field][0]+d['effective_cross'][field][0])
        close(d['all_cross'][field][0],d['effective_cross'][field][0]+d['harmful_cross'][field][0])
    for s in ('wrong','harmful_cross'):
        close(d[s]['share'][0]*d['added'][0],d[s]['contrib'][0])
    assert d['reconstruction_error']<1.e-10


def run():
    assert __debug__
    a=read('audit.json')
    assert a['replay']<.003 and max(v for k,v in a.items() if k!='replay')<1e-8
    data=read('parts.json')
    orig=read('../G0d/outcomes.json')
    primary=['first96','active480']
    for scope in primary+['all480']:
        s=data[scope]
        m=s['mae']
        assert s['groups']==orig[scope]['segments'] and s['windows']==orig[scope]['windows']
        assert s['blocks']==s['windows']*(6 if scope=='first96' else 30)
        for k,v in orig[scope]['MAE'].items():close(m[k],v)
        for k,parts in s['decomp'].items():
            if k=='order_change':expected=m['ordered']-m['native']
            elif k=='readout_change':expected=m['head']-m['native']
            else:expected=m[k]-m['shared']
            verify_parts(parts,s['blocks'],expected)
        v=s['head_vs']
        for k,row in v.items():
            close(row['delta'][0],m['head']-m[k])
            close(row['gain'],1-m['head']/m[k])
        close(s['random_change'][0],m['head_meanerr']-m['native_meanerr'])
        close(s['interaction'][0],v['native']['delta'][0]-s['random_change'][0])
        def passes(k):return v[k]['gain']>=.03 and v[k]['delta'][2]<0
        checks=dict(readout=passes('native') and v['native']['folds']>=3,
                    interaction=s['interaction'][2]<0,
                    stronger_test=all(passes(k) for k in ('shared','history','physical','head_meanerr','head_ensemble'))
                    and all(v['head'+k]['gain']>0 for k in ('42','123','789')) and v['shared']['folds']>=3)
        assert s['tests']==checks
        print(scope,checks)
    for k,p in data['gates'].items():
        assert p==all(data[n]['tests'][k] for n in primary)
    losing=[data[n]['decomp']['ordered']['wrong_minus_cross'] for n in primary]
    result='wrong' if all(v[1]>0 for v in losing) else ('harmful_cross' if all(v[2]<0 for v in losing) else 'uncertain')
    assert data['dominant']==result
    z=data['power_direction']
    assert sum(z[k]['blocks'] for k in ['up','down','flat'])+z['excluded_blocks']==data['active480']['blocks']
    for k in ['up','down']:
        row=z[k]
        assert row['segments']==z['common_segments']
        for m in ['head','ordered','native']:
            verify_parts(row[m],row['blocks'],row['mae'][m]-row['mae']['shared'])
    m=synthetic()
    assert m['fd_error']<1.e-6 and m['direct_error']<1.e-9
    test=[row for j in range(2) for row in read('synthetic%d.json'%j)['checks']]
    assert sorted(row['seed'] for row in test)==[0,42,123,789]
    assert all(max(row['errors'].values())<1.e-9 and row['replay']<.003 for row in test)
    print('Dominant incremental harm:',result,'Nonzero synthetic contrasts:',
          sum(row['synthetic_nonzero'] for row in test))


if __name__=='__main__':run()
