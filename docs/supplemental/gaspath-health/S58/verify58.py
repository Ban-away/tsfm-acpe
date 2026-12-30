"""Audit published aggregates against paired estimates, no private paths required."""
import csv,math
from pathlib import Path
assert not __import__('sys').flags.optimize
def rows(name,n,key):
    with (Path(__file__).parent/(name+'.csv')).open(encoding='utf8') as f:rr=list(csv.DictReader(f))
    assert len(rr)==n==len({tuple(r[k] for k in key.split()) for r in rr})
    for r in rr:
        for k in r:
            if k not in 'clock subset model control metric mode term part'.split():
                r[k]=float(r[k]);assert math.isfinite(r[k])
    return rr
def near(x,y):
    assert abs(x-y)<1e-10,(x,y)
def main():
    F=rows('folds',4,'fold')
    assert sum(r['held'] for r in F)==8719
    for r in F:
        assert r['overlaps']==0 and r['held']+r['train']==8719 and max(list(r.values())[6:])<.001
    assert max(r['replay'] for r in rows('fit',12,'model'))<1e-8
    for r in rows('limits',20,'model'):
        assert 0<=r['calibration']<=.01+1e-12
        for c in 'NPT':near(r['bound'+c],r[c]*r['joint'])
    H=rows('transfer',16,'part model')
    assert sum(r['windows'] for r in H)==4*(8719+7859+17897+17840)
    assert all(sum(r['gpu']==i for r in H)==8 for i in [0,1])
    assert max(max(r['replay'],r['mean_error']) for r in H)<.003
    for r in rows('replay',2,'clock'):
        assert r['power']<.001 and max(list(r.values())[2:])<1e-7
    rows('magnitude',12,'clock subset term')
    N=rows('metrics',184,'clock subset model')
    E=rows('response',900,'clock subset model control metric')
    M=rows('monitor',2576,'clock subset model control metric')
    A=rows('interaction',20,'clock subset mode metric')
    T,I='add_parallel_pre','sep_parallel_pre'
    counts={'original':[(17708,30),(533,30)],'other':[(17652,30),(504,29)]}
    for clock in counts:
        for sub in ('all','active'):
            def within(a):return [r for r in a if r['clock']==clock and r['subset']==sub]
            d={r['model']:r for r in within(N)}
            assert len(d)==46
            for r in d.values():
                assert (r['windows'],r['groups'])==counts[clock][int(sub=='active')]
                near(r['mean480'],(r['absN']/20+r['absP']/5+r['absT'])/3)
            for r in within(A):
                k=r['metric'];m=r['mode']
                near(r['pre_change'],d[I][k]-d[T][k])
                near(r['random_change'],d['sep_rand_'+m][k]-d['add_rand_'+m][k])
                near(r['interaction'],r['pre_change']-r['random_change'])
            for r in within(E+M):
                u=r['model'];v=r['control'];k=r['metric']
                if v=='fixed_T54':v='parallel_pre'
                else:near(r['candidate'],d[u][k])
                near(r['baseline'],d[v][k])
                near(r['delta'],r['candidate']-r['baseline'])
                if 'reduction' in r:near(r['reduction'],1-r['candidate']/r['baseline'])
                else:assert 0<=r['candidate']<=1 and 0<=r['baseline']<=1
                assert r['lo']<=r['hi']
            for cand in (T,I):
                # sep_* are structural controls, not competitors of the unmodified readout.
                comp=set(d)-{cand}
                if cand==T:comp={m for m in comp if not m.startswith('sep_')}
                seed={m for m in comp if m.endswith(('42','123','789'))}
                main=comp-seed
                for metric in (['mean480','block480']+(['first96'] if sub=='all' else [])):
                    p={r['control']:r for r in within(E) if r['model']==cand and r['metric']==metric}
                    assert set(p)==set(d)-{cand}
                    print(clock,sub,cand,metric,'pooled',sum(p[k]['reduction']>=.03 and p[k]['hi']<0 for k in main),len(main),
                          'seeds',sum(p[k]['delta']<0 for k in seed),len(seed))
                def ok(k):
                    v=[r for r in within(M) if r['model']==cand and r['control']==k]
                    assert len(v)==7
                    return all(round(r['delta'],10)<=0 if r['metric']=='bg' else round(r['delta'],10)>=0 for r in v)
                print(clock,sub,cand,'monitor',sum(map(ok,main)),len(main),'seeds',sum(map(ok,seed)),len(seed))
    print('AGGREGATES VERIFIED')
if __name__=='__main__':main()
