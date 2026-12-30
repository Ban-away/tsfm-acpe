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
    assert not __import__('sys').flags.optimize
    assert hashlib.sha256((D/'protocol.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()=='d7c0e23f316acf87ab8066e1bd9627ce550695a629e15534aa2655ff2a62cc19'
    fam=('rand','tcn','gru')
    seeds=('42','123','789')
    primary=('first96','active480')
    masks=primary+('all480','up480','down480','short480')
    tags=('original','other')
    reps=[f+s for f in fam for s in seeds]
    nets=['parallel_pre']+reps
    combined=[f+'_'+g for f in fam for g in ('mean','ensemble')]
    controls=['common','history','last','tail']+combined
    extra=['history_tail','last_tail']
    equal=['tail']+extra+combined
    for k,r in enumerate(read('isolation',5)):
        assert int(r['fold'])==k and int(r['map_groups'])==[21,21,21,21,28][k]
        assert int(r['held_windows'])==[1964,3397,1702,1656,0][k]
        assert int(r['fit_windows'])+int(r['held_windows'])==8719
        assert int(r['fit_groups'])+int(r['held_groups'])==27
        assert (int(r['cal_groups']),int(r['late_groups']))==(17,41)
        assert all(int(r[j])==0 for j in ['map_held','map_cal','map_late','cal_late'])
        assert int(r['gap_seconds'])>=0 and float(r['tail_replay'])<1e-7
    for i,r in enumerate(read('fit',12)):
        assert r['model']==(nets+extra)[i] and int(r['device'])==i%2
        assert (int(r['windows']),int(r['segments']),int(r['tail']))==(8719,27,16)
        assert int(r['columns'])=={'last_tail':62,'history_tail':141}.get(r['model'],63)
        assert float(r['error'])<1e-7
    rows=read('oof',40)
    assert {(r['model'],int(r['fold'])) for r in rows}=={(k,i) for k in nets for i in range(4)}
    for r in rows:
        assert int(r['windows'])==[1964,3397,1702,1656][int(r['fold'])]
        assert int(r['probes'])==(19 if r['model'] in nets[:4] else 13) and float(r['error'])<.003
    late=read('late0',6)+read('late1',6)
    assert {(r['clock'],r['model']) for r in late}=={(t,k) for k in nets[4:] for t in tags}
    assert all(int(r['samples'])==13 and float(r['error'])<.003 for r in late)
    eff=index('effects',252,'control')
    path=index('path',756,'control','channel')
    adapt=index('change',384,'model','channel')
    gap=index('gap',360,'control','channel')
    ref=index('reference',12)
    audit=index('audit',12)
    results=[]
    for c in masks:
        for t in tags:
            anchor=eff[t,c,'tail']
            if c in primary:
                assert (int(anchor['windows']),int(anchor['groups']))=={
                    ('original','first96'):(17708,30),('other','first96'):(17652,30),
                    ('original','active480'):(533,30),('other','active480'):(504,29)}[t,c]
            def align(d):
                assert (d['windows'],d['groups'])==(anchor['windows'],anchor['groups'])
            for f,n in [(ref,19),(audit,146)]:
                d=f[t,c]
                align(d)
                assert int(d['checks'])==n and float(d['max_error'])<1e-8 and float(d['replay_error'])<1e-7
            for k in controls+extra+reps:
                r=eff[t,c,k]
                align(r);verify(r,'pretrained','baseline')
                close(r['pretrained'],anchor['pretrained'])
                points=[path[t,c,k,ch] for ch in ['speed','pressure','temp']]
                for u in points:align(u);verify(u,'pretrained','baseline')
                for name in ('pretrained','baseline','delta'):
                    close(r[name],sum(float(u[name])/s for u,s in zip(points,[20.,5.,1.]))/3.)
            for ch in ['joint','temp']:
                def row(k):return eff[t,c,k] if ch=='joint' else path[t,c,k,ch]
                tr=adapt[t,c,nets[0],ch]
                close(row('tail')['pretrained'],tr['with_tail'])
                for k in nets+combined:
                    u=adapt[t,c,k,ch]
                    align(u);verify(u,'with_tail','without_tail')
                    if k==nets[0]:continue
                    close(row(k)['baseline'],u['with_tail'])
                    v=gap[t,c,k,ch];align(v)
                    close(row(k)['delta'],v['new_gap'])
                    close(v['old_gap'],float(tr['without_tail'])-float(u['without_tail']))
                    close(v['delta'],float(v['new_gap'])-float(v['old_gap']))
                    close(v['delta'],float(tr['delta'])-float(u['delta']))
                for f in fam:
                    close(row(f+'_mean')['baseline'],sum(float(row(f+s)['baseline']) for s in seeds)/3.)
                passed_main=sum(passed(row(k)) for k in controls)
                passed_equal=sum(passed(row(k)) for k in equal)
                signs=sum(float(row(k)['delta'])<0 for k in reps)
                low=min(equal,key=lambda k:float(row(k)['reduction']))
                print(t,c,ch,'main',passed_main,'equal',passed_equal,'signs',signs,
                      'smallest',low,round(100*float(row(low)['reduction']),5))
                if c in primary and ch=='joint':results.append((passed_main,passed_equal,signs))
    assert len(results)==4
    print('PRIMARY /40, EQUAL UNIQUE /36, SEED DIRECTION /36',list(map(sum,zip(*results))))
    print('Original intersection',all(n==10 and s==9 for n,e,s in results),
          'matched intersection',all(e==9 and s==9 for n,e,s in results))

if __name__=='__main__':main()
