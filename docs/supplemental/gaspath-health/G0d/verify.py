"""Check public aggregates, locked criteria and recurrence invariants. Standard library only."""
from pathlib import Path
import math,json
root=Path(__file__).resolve().parent


def load(name):
    return json.loads((root/(name+'.json')).read_text(encoding='utf8'))


def redact(data):
    return {k:v if v['groups']>=3 else {a:v[a] for a in ('pairs','groups')}
            for k,v in data.items()}


def audit():
    support=load('support')
    pairs=load('comparisons')
    assert redact(pairs)==pairs and support['clock_candidates']==2118625
    for name,c in support['counts'].items():
        for layer in ('geometry','command'):
            a=c[layer]
            row=pairs[name+'_'+layer]
            assert row['pairs']==a['pairs'] and row['groups']==a['groups']<12
            if layer=='command':
                assert not (a['pairs']>=30 and 3*a['largest']<=a['pairs'])
                continue
            for key,limit in [('power',25),('temperature',.5),('pressure',.3),('hours',24)]:
                lo,hi=row['distance'][key]
                assert 0<=lo<=hi<=limit
            assert row['all_command']<=row['plus_command_shape']<=row['pre_gap_both']<=row['pairs']
            print(name,row['pairs'],row['groups'],c['command']['pairs'],row['delta']['exhaust']['segment_mean'])
    # C is odd under global sign inversion at fixed history. No separate directional poles.
    def step(xs):
        a=math.exp(-1/6)
        U=D=C=0.
        for i,x in enumerate(xs):
            u,d=max(0,x),max(0,-x)
            e=1+i//16
            U,D,C=a*U+u*e,a*D+d*e,a*C+d*U-u*D
        return U,D,C
    assert step([1.]*32)[2]==0 and step([1.,-1.])[2]==1.
    seq=[.3,-.2,.1,-.7]*16
    U,D,C=step(seq)
    d,u,c=step([-v for v in seq])
    assert max(abs(U-u),abs(D-d),abs(C+c))<1.e-12
    qa=load('causal')
    assert all(qa[n]<1e-8 for n in ('recursion','after_block','shift_error','power_error','target_error','orthogonality'))
    for j,s in enumerate((0,42,123,789)):
        z=load('worker'+str(j))
        assert z['seed']==s and z['replay']<.003 and z['zero']==0 and z['base_gap']<1e-8 and z['qr']<1e-6
    o=load('outcomes')
    def same(a,b):
        assert abs(a-b)<1.e-11
    for scope in ('first96','active480','all480'):
        a=o[scope]
        assert (a['windows'],a['segments'])==((210,21) if scope=='active480' else (8719,27))
        m=a['MAE']
        for method in ('native','ordered'):
            same(m[method+'_meanerr'],sum(m[method+s] for s in ('42','123','789'))/3)
        vs=a['ordered_vs']
        for key,item in vs.items():
            same(item['delta'],m['ordered']-m[key])
            same(item['gain'],1-m['ordered']/m[key])
            assert item['n']==a['segments'] and item['high']>=item['low']
        same(a['interaction']['delta'],m['ordered']-m['native']-m['ordered_meanerr']+m['native_meanerr'])
        verdict={s:vs[s]['gain']>=.03 and vs[s]['high']<0 for s in
                 ('native','physical','linear','outside','history','shared','ordered_meanerr','ordered_ensemble')}
        verdict.update(folds=vs['native']['folds']>=3,
                       seed_direction=all(m['ordered']<m['ordered'+s] for s in ('42','123','789')),
                       interaction=a['interaction']['high']<0)
        assert verdict==a['tests'] and all(verdict.values())==a['pass_scope']
        print(scope,vs['native']['gain'],a['pass_scope'])
    assert o['proceed']==(o['first96']['pass_scope'] and o['active480']['pass_scope'])
    print('proceed',o['proceed'])


if __name__=='__main__':
    assert __debug__
    audit()
