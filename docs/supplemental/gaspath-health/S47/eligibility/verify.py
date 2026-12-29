"""Cross-check the archived cohort accounting without any private samples or packages."""
from pathlib import Path
import csv

HERE=Path(__file__).resolve().parent


def data(name):
    file=HERE/(name+'.csv')
    if not file.exists() and name.startswith('../../S'):
        stage,key=name[7:].split('/')
        file=HERE.parents[1]/('s'+stage+'_codex')/(key+'.csv')
    with file.open(encoding='utf-8',newline='') as handle:
        rows=list(csv.DictReader(handle))
    assert rows and all(None not in r and all(r.values()) for r in rows)
    return rows


def one(name,**kw):
    r=[v for v in data(name) if all(v[k]==str(x) for k,x in kw.items())]
    assert len(r)==1,(name,kw)
    return r[0]


def nums(r,keys):
    return tuple(int(r[k]) for k in keys.split())


def main():
    periods=['fit','cal','late','all']
    for key in ('cohorts','windows'):
        assert len(data(key))==len(periods)
        rows=[one(key,period=i) for i in periods]
        for col in rows[0]:
            if col!='period':
                assert sum(int(v[col]) for v in rows[:3])==int(rows[3][col])
    x=one('archive')
    assert nums(x,'minute_mismatch second_mismatch')==(0,0)
    assert int(x['second_rows'])==int(one('../../S23/coverage')['seconds'])
    assert int(x['time_candidates'])>=int(x['valid_windows'])+int(x['missing_end_month'])
    for period in periods:
        g=one('cohorts',period=period)
        p,s,b,e=nums(g,'primary shifted both either')
        assert p+s-b==e<=int(g['clock_possible'])<=int(g['at_least_14'])<=int(g['segments'])
        available=e
        for j,step in enumerate(['main','offset','bench','aligned','power','holds','events','pair','grid','extended']):
            item=one('contact',period=period,record=step)
            before,n,rest=nums(item,'before removed remaining')
            assert before==available and before-n==rest>=0
            available=rest
            if j==1:assert e-available==int(g['in_s47'])
            if j==3:assert available==int(g['after_main_bench'])
            if j==8:assert available==int(g['after_prior_seconds'])
        assert available==int(g['unmatched'])==0
        assert nums(one('windows',period=period),'unmatched_primary unmatched_shifted')==(0,0)
    assert len(data('contact'))==40
    a=one('cohorts',period='all')
    w=one('windows',period='all')
    outside=int(a['either'])-int(a['in_s47'])
    s=one('../../S23/actual',fit='all',cohort='cal',seconds=96,model='triple')
    h=one('../../S23/natural_safe',fold=1,stratum='all',model='ridge',seconds=96)
    r=one('../../S29/support',cohort='fit')
    proofs=[('s23_power_fit',s,'train train_groups','fit','power'),
            ('s23_power_calibration',s,'events groups','cal','power'),
            ('s23_hold_evaluation',h,'windows segments','cal','holds'),
            ('s29_pair_fit',r,'supported supported_groups','fit','pair')]
    assert len(data('provenance'))==len(proofs)
    remaining=outside
    for role,ref,cols,period,source in proofs:
        z=one('provenance',prior_role=role)
        assert nums(z,'prior_examples prior_segments')==nums(ref,cols)
        n=int(z['assigned_segments'])
        assert int(one('contact',period=period,record=source)['removed'])==n
        assert n<=int(z['prior_examples_in_assigned'])<=int(z['prior_examples'])
        remaining-=n
        assert int(z['remaining'])==remaining
    assert remaining==0
    for k in ('primary','shifted'):
        assert sum(int(v[k+'_windows']) for v in data('provenance'))==int(w['outside_'+k])
    total=sum(nums(w,'primary shifted'))
    assigned=sum(nums(w,'outside_primary outside_shifted'))
    assert total==int(x['valid_windows'])
    old=[sum(int(v['windows']) for v in data('../../S46/clock')),
         sum(int(one('../metrics',phase=z,method='parallel_pre',sample='other',subset='all')['windows']) for z in ['late','short'])]
    for name in ['rand123','rand789']:
        assert old==[int(one('../'+name,sample=sample)['windows']) for sample in ['original','other']]
    assert old[0]+int(w['outside_primary'])==int(w['primary'])
    shifted_reuse=0
    for p in ['fit','cal']:
        z=one('windows',period=p)
        shifted_reuse+=int(z['shifted'])-int(z['outside_shifted'])
    assert total==sum(old)+shifted_reuse+assigned
    add=one('additional')
    assert int(add['contiguous_blocks'])<2 and int(add['per_signal_count_fields'])<4
    print('Segments: eligible, already in S47, assigned to prior uses, unresolved',
          int(a['either']),int(a['in_s47']),outside,remaining)
    print('Windows: total, S47, shifted fitting/calibration in used groups, other used groups',
          total,sum(old),shifted_reuse,assigned)
    print('Additional stream: contiguous stretches, per-signal count columns',
          *nums(add,'contiguous_blocks per_signal_count_fields'))
    print('PASS accounting only. The external model comparison has no new sample.')

if __name__=='__main__':
    main()
