"""Independent aggregate checks and conjunctive decision. Can run offline."""
from pathlib import Path
import math,csv
assert not __import__('sys').flags.optimize
def rows(name,count,key):
    with (Path(__file__).parent/(name+'.csv')).open(encoding='utf8') as f:
        data=list(csv.DictReader(f))
    assert len(data)==count==len({tuple(r[k] for k in key.split()) for r in data})
    for r in data:
        for k in r:
            if k not in 'clock model part control condition metric random'.split():
                r[k]=float(r[k]);assert math.isfinite(r[k])
    return data
def near(x,y):
    assert abs(x-y)<1e-11,(x,y)
def main():
    a=rows('audit',2,'clock')
    assert all(r['gap_seconds']==100 and r['power_error']<.001 and max(list(r.values())[3:])<1e-7 for r in a)
    t=rows('transfer',12,'part model')
    assert sum(r['windows'] for r in t)==4*(7859+17897+17840)
    assert max(r['replay'] for r in t)<.003 and max(r['orthogonal'] for r in t)<1e-10
    assert all(sum(r['gpu']==i for r in t)==6 for i in [0,1])
    for r in rows('limits',10,'model'):
        assert 0<=r['calibration']<=.01+1e-12
        for c in 'NPT':near(r['bound'+c],r[c]*r['joint'])
    E=rows('response',198,'clock condition control')
    M=rows('monitor',952,'clock condition control metric')
    A=rows('attribution',12,'clock condition random')
    counts={'original':[(17708,30),(533,30)],'other':[(17652,30),(504,29)]}
    seeds={x+str(k) for x in ('rand','tcn','gru','I_rand','O_rand') for k in [42,123,789]}
    ref={'parallel_pre','O_parallel_pre','common','history','last','tail','last_tail','history_tail'}
    ref|={x+'_'+s for x in ('rand','tcn','gru','I','O') for s in ('mean','ensemble')}
    for r in E+M+A:
        assert (r['windows'],r['groups'])==counts[r['clock']][int(r['condition'].startswith('active'))]
        assert r['lo']<=r['hi']
        if 'interaction' in r:near(r['interaction'],r['pre_change']-r['random_change'])
        else:near(r['delta'],r['candidate']-r['baseline'])
    for r in E:near(r['reduction'],1-r['candidate']/r['baseline'])
    for clock in counts:
        for cond in ('first96','active480','all480'):
            p={r['control']:r for r in E if r['clock']==clock and r['condition']==cond}
            assert set(p)==ref|seeds
            assert len({r['candidate'] for r in p.values()})==1
            g=[r for r in A if r['clock']==clock and r['condition']==cond]
            for r in g:
                near(r['pre_change'],p['parallel_pre']['delta'])
                near(r['random_change'],p['I_'+r['random']]['baseline']-p['rand_'+r['random']]['baseline'])
            print(clock,cond,'main',sum(p[k]['reduction']>=.03 and p[k]['hi']<0 for k in ref),len(ref),
                  'seeds',sum(p[k]['delta']<0 for k in seeds),len(seeds),'interaction',sum(r['hi']<0 for r in g),len(g))
        for sub in ('all','active'):
            p={}
            for r in M:
                if r['clock']==clock and r['condition']==sub:
                    p.setdefault(r['control'],{})[r['metric']]=r
            assert set(p)==ref|seeds|{'fixed_T'}
            for val in p.values():
                assert set(val)=={'bg','N','P','T','rampN','rampP','rampT'}
                for k,v in val.items():
                    assert 0<=v['candidate']<=1 and 0<=v['baseline']<=1
                    near(v['candidate'],p['parallel_pre'][k]['candidate'] if val!=p['fixed_T'] else v['candidate'])
            for k,v in p['fixed_T'].items():near(v['baseline'],p['parallel_pre'][k]['baseline'])
            def passes(v):
                return all(r['delta']<=1e-12 if k=='bg' else r['delta']>=-1e-12 for k,r in v.items())
            print(clock,sub,'monitor',sum(passes(p[k]) for k in ref),len(ref),'fixed',passes(p['fixed_T']))
    print('AGGREGATES CHECKED')
if __name__=='__main__':main()
