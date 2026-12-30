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
    assert hashlib.sha256((D/'protocol.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()=='905513961e8bf199c97d49aa33b8692b7130b30865695e21380abcca8cabb231'
    models={'hybrid42','hybrid123','hybrid789'}
    targets=[1964,3397,1702,1656]
    counts=[7,7,6,7]
    swap=read('swap',3)
    assert {r['model'] for r in swap}==models
    for r in swap:
        assert int(r['checks'])==(4 if r['model']=='hybrid789' else 2)
        assert int(r['preserved'])>0 and int(r['block_tensors'])>=sum(int(r['layer'+str(j)]) for j in range(12))
        assert all(int(r['layer'+str(j)])>0 for j in range(12))
    maps=read('fit',15)
    assert {(r['model'],int(r['fold'])) for r in maps}=={(m,k) for m in models for k in range(5)}
    for r in maps:
        i=int(r['fold'])
        assert int(r['windows'])==(8719-targets[i] if i<4 else 8719)
        assert int(r['segments'])==(27-counts[i] if i<4 else 27)
        assert int(r['held_or_full'])==(targets[i] if i<4 else 8719)
        assert max(float(r['fine_error']),float(r['coarse_error']))<1e-7
    checks=read('encoder',3)
    fw=read('forward',6)
    assert {r['model'] for r in checks}==models
    assert {(r['model'],r['clock']) for r in fw}=={(m,c) for m in models for c in ('original','other')}
    for r in checks+fw:
        assert int(r['probes'])==13 and float(r['cross_error'])==float(r['native_modules'])==0
        assert max(float(r['native_error']),float(r['batch_error']))<.003
        if 'prediction_error' in r:
            assert float(r['prediction_error'])<.003
            assert int(r['windows'])==(17897 if r['clock']=='original' else 17840)
        else:assert float(r['regression_error'])<1e-7
    for table,n in [('reference',19),('audit',33)]:
        records=read(table,12)
        assert len({(r['clock'],r['condition']) for r in records})==12
        for u in records:
            assert int(u['checks'])==n and float(u['max_error'])<1e-8
            if table=='audit':assert float(u['replay_error'])<1e-7
    eff=index('effects',228,'control')
    comp=index('change',60,'control')
    blk=index('blocks',60,'control')
    path=index('path',48,'channel')
    fam=['rand','tcn','gru']
    reps=[f+str(seed) for f in fam for seed in (42,123,789)]
    controls=['common','history','last','tail']+[f+'_'+k for f in fam for k in ('mean','ensemble')]
    verdict=[]
    for tag in ['original','other']:
        for c in ['first96','active480','all480','up480','down480','short480']:
            q=blk[tag,c,'hybrid_mean']
            verify(q,'pretrained','hybrid')
            if c in ('first96','active480'):
                assert (int(q['windows']),int(q['groups']))=={
                    ('original','first96'):(17708,30),('other','first96'):(17652,30),
                    ('original','active480'):(533,30),('other','active480'):(504,29)}[tag,c]
            for key in controls+reps:
                r=eff[tag,c,key]
                assert (r['windows'],r['groups'])==(q['windows'],q['groups'])
                verify(r,'pretrained','baseline')
                close(r['pretrained'],q['pretrained'])
                if key.startswith('rand'):
                    h='hybrid'+key[4:]
                    s=comp[tag,c,h]
                    u=blk[tag,c,h]
                    assert (u['windows'],u['groups'])==(s['windows'],s['groups'])==(q['windows'],q['groups'])
                    verify(s,'hybrid','random')
                    verify(u,'pretrained','hybrid')
                    close(s['random'],r['baseline'])
                    close(u['hybrid'],s['hybrid'])
                    close(u['pretrained'],r['pretrained'])
                    close(r['delta'],float(s['delta'])+float(u['delta']))
            for f in fam:
                close(eff[tag,c,f+'_mean']['baseline'],sum(float(eff[tag,c,k]['baseline']) for k in reps if k.startswith(f))/3.)
            close(q['hybrid'],sum(float(blk[tag,c,k]['hybrid']) for k in models)/3.)
            for ch in ('speed','pressure','temp','joint'):verify(path[tag,c,ch],'pretrained','hybrid')
            for name in ('pretrained','hybrid','delta','lo','hi','lower'):close(path[tag,c,'joint'][name],q[name])
            for name in ('pretrained','hybrid','delta'):close(q[name],sum(float(path[tag,c,ch][name]) for ch in ('speed','pressure','temp'))/3)
            n=sum(passed(eff[tag,c,k]) for k in controls)
            d=sum(float(eff[tag,c,k]['delta'])<0 for k in reps)
            ok=all(passed(blk[tag,c,'hybrid_'+s]) for s in ('mean','ensemble'))
            hdir=sum(float(blk[tag,c,k]['delta'])<0 for k in models)
            print(tag,c,'original controls',n,'seeds',d,'block test',ok,'directions',hdir)
            if c in ('first96','active480'):verdict.append((n==10 and d==9,ok and hdir==3))
    assert len(verdict)==4
    print('Four-condition intersection, S52 / matched blocks',
          [all(v[j] for v in verdict) for j in range(2)])
if __name__=='__main__':main()
