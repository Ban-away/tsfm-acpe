"""Local no-data checks, including pass/fail rules fixed before the GPU work."""
from pathlib import Path
import csv,math,hashlib
D=Path(__file__).resolve().parent
def read(key,n):
    with (D/(key+".csv")).open(encoding="utf8",newline="") as f:
        rows=csv.DictReader(f)
        assert len(set(rows.fieldnames))==len(rows.fieldnames)
        data=list(rows)
        assert len(data)==n
        for row in data:
            assert None not in row and all(row.values())
            for k,v in row.items():
                if k not in {"clock","condition","method","control","path","channel","model"}:
                    assert math.isfinite(float(v))
    return data
def index(key,n,*by):
    entries={(r["clock"],r["condition"],*(r[k] for k in by)):r for r in read(key,n)}
    assert len(entries)==n
    return entries
def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-9),(x,y)
def passed(x):
    return float(x["reduction"])>=.03 and float(x["hi"])<0
def verify(r,l,h):
    close(float(r[l])-float(r[h]),r["delta"])
    close(1-float(r[l])/float(r[h]),r["reduction"])
    assert float(r["lo"])<=float(r["hi"]) and 0<=int(r["lower"])<=int(r["groups"])
def main():
    assert hashlib.sha256((D/'protocol.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()=='639d785d36f6fd7e68925f2ec10b008841b4330982f88ed3adf83f892b28964b'
    models={'parallel_pre','rand42','rand123','rand789'}
    targets=[1964,3397,1702,1656]
    counts=[7,7,6,7]
    for j,r in enumerate(read('partition',4)):
        assert int(r['fold'])==j
        assert int(r['train_windows'])==8719-targets[j] and int(r['target_windows'])==targets[j]
        assert int(r['train_groups'])==27-counts[j] and int(r['target_groups'])==counts[j]
        assert int(r['map_groups'])==21 and int(r['map_windows'])>0
        assert int(r['overlap'])==int(r['map_overlap'])==0
        assert max(float(r[col]) for col in ('history_error','target_error','held_history_error','held_target_error'))<.001
    maps=read('fit',20)
    assert {(r['model'],int(r['fold'])) for r in maps}=={(m,k) for m in models for k in range(5)}
    for r in maps:
        i=int(r['fold'])
        assert int(r['windows'])==(8719-targets[i] if i<4 else 8719)
        assert int(r['segments'])==(27-counts[i] if i<4 else 27)
        assert int(r['held_or_full'])==(targets[i] if i<4 else 8719)
        assert max(float(r['fine_error']),float(r['coarse_error']))<1e-7
    checks=read('encoder',4)
    fw=read('forward',8)
    assert {r['model'] for r in checks}==models
    assert {(r['model'],r['clock']) for r in fw}=={(m,c) for m in models for c in ('original','other')}
    for r in checks+fw:
        assert int(r['probes'])==13 and float(r['cross_error'])==float(r['native_modules'])==0
        assert max(float(r['native_error']),float(r['batch_error']))<.003
        if 'prediction_error' in r:
            assert float(r['prediction_error'])<.003
            assert int(r['windows'])==(17897 if r['clock']=='original' else 17840)
        else:assert float(r['regression_error'])<1e-7
    for table,n in [('reference',19),('audit',34)]:
        records=read(table,12)
        assert len({(r['clock'],r['condition']) for r in records})==12
        for u in records:
            assert int(u['checks'])==n and float(u['max_error'])<1e-8
            if table=='audit':assert float(u['replay_error'])<1e-7
    eff=index('effects',228,'control')
    comp=index('change',72,'method')
    gap=index('interaction',60,'control')
    path=index('path',48,'channel')
    fam=['rand','tcn','gru']
    reps=[f+str(seed) for f in fam for seed in (42,123,789)]
    controls=['common','history','last','tail']+[f+'_'+k for f in fam for k in ('mean','ensemble')]
    verdict=[]
    for tag in ['original','other']:
        for c in ['first96','active480','all480','up480','down480','short480']:
            q=comp[tag,c,'parallel_pre']
            verify(q,'linear','native')
            if c in ('first96','active480'):
                assert (int(q['windows']),int(q['groups']))=={
                    ('original','first96'):(17708,30),('other','first96'):(17652,30),
                    ('original','active480'):(533,30),('other','active480'):(504,29)}[tag,c]
            for key in controls+reps:
                r=eff[tag,c,key]
                assert (r['windows'],r['groups'])==(q['windows'],q['groups'])
                verify(r,'pretrained','baseline')
                close(r['pretrained'],q['linear'])
                if key.startswith('rand'):
                    s=comp[tag,c,key]
                    verify(s,'linear','native')
                    close(s['linear'],r['baseline'])
                    u=gap[tag,c,key]
                    close(u['linear_gap'],r['delta'])
                    close(u['native_gap'],float(q['native'])-float(s['native']))
                    close(u['delta'],float(u['linear_gap'])-float(u['native_gap']))
                    close(u['delta'],float(q['delta'])-float(s['delta']))
            for f in fam:
                close(eff[tag,c,f+'_mean']['baseline'],sum(float(eff[tag,c,k]['baseline']) for k in reps if k.startswith(f))/3.)
            for ch in ('speed','pressure','temp','joint'):verify(path[tag,c,ch],'linear','native')
            for name in ('linear','native','delta','lo','hi','lower'):close(path[tag,c,'joint'][name],q[name])
            for name in ('linear','native','delta'):close(q[name],sum(float(path[tag,c,ch][name]) for ch in ('speed','pressure','temp'))/3)
            n=sum(passed(eff[tag,c,k]) for k in controls)
            d=sum(float(eff[tag,c,k]['delta'])<0 for k in reps)
            rand=all(passed(eff[tag,c,'rand_'+s]) for s in ('mean','ensemble')) and all(float(eff[tag,c,k]['delta'])<0 for k in reps[:3])
            weak=min(controls,key=lambda k:float(eff[tag,c,k]['reduction']))
            print(tag,c,'controls',n,'seeds',d,'random',rand,'smallest',weak,
                  round(100*float(eff[tag,c,weak]['reduction']),4))
            if c in ('first96','active480'):verdict.append((n==10 and d==9,rand))
    assert len(verdict)==4
    print('Four-condition intersection, all controls / matched random',
          [all(v[j] for v in verdict) for j in range(2)])
if __name__=='__main__':main()
