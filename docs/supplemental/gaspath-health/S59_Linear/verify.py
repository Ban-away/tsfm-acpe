"""Aggregate checks, no machine records or PyTorch required."""
import csv, math
from pathlib import Path
D=Path(__file__).resolve().parent
ref=D.parent/'S54'
if not ref.exists():ref=D.parent/'s54_codex'
def read(file,n):
    with file.open(encoding='utf8') as f: rows=list(csv.DictReader(f))
    assert len(rows)==n
    return rows
def close(a,b):
    assert abs(float(a)-float(b))<1e-8,(a,b)
def run():
    assert __debug__
    cv=read(D/'validation.csv',28)
    grid=read(D/'selection.csv',7)
    for i,alpha in enumerate([.00053,.0053,.053,.53,5.3,53.,530.]):
        a=[x for x in cv if int(x['index'])==i]
        assert [int(x['fold']) for x in a]==list(range(4))
        assert [int(x['windows']) for x in a]==[1964,3397,1702,1656]
        assert [int(x['groups']) for x in a]==[7,7,6,7]
        for x in a:
            assert int(x['overlap'])==0 and float(x['replay'])<1e-8
            close(x['alpha'],alpha)
        close(grid[i]['alpha'],alpha)
        close(grid[i]['loss'],sum(float(x['loss'])*int(x['groups']) for x in a)/27)
    assert [x for x in grid if int(x['chosen'])]==[min(grid,key=lambda x:(float(x['loss']),-float(x['alpha'])))]
    assert all(float(x['replay'])<1e-8 for x in read(D/'fit.csv',3))
    old={(x['clock'],x['condition']):x for x in read(ref/'effects.csv',252) if x['control']=='tail'}
    seen={};checks=[]
    for x in read(D/'effects.csv',192):
        key=x['clock'],x['condition']
        z=old[key]
        assert (x['windows'],x['groups'])==(z['windows'],z['groups'])
        l,r,c=x['left'],x['right'],x['channel']
        k=(*key,l,r,c)
        assert k not in seen
        seen[k]=x
        a,b=float(x['candidate']),float(x['baseline'])
        close(a-b,x['delta']);close(1-a/b,x['reduction'])
        assert float(x['lo'])<=float(x['hi']) and 0<=int(x['lower'])<=int(x['groups'])
        if c=='joint' and l=='T':close(z['pretrained'],a)
        if c=='joint' and r=='tail':close(z['baseline'],b)
        if c=='joint' and key[1] in ('first96','active480') and r!='tail':
            checks.append(float(x['reduction'])>=.03 and float(x['hi'])<0)
    for key in old:
        for c in ('joint','temp','speed','pressure'):
            t=seen[*key,'T','L',c]
            close(t['baseline'],seen[*key,'LT','L',c]['baseline'])
            close(t['baseline'],seen[*key,'L','tail',c]['candidate'])
            close(t['candidate'],seen[*key,'T','L0',c]['candidate'])
        for l,r in [('T','L0'),('T','L'),('LT','L'),('L','tail')]:
            for field in ('candidate','baseline'):
                joint=sum(float(seen[*key,l,r,c][field])/amp for c,amp in zip(('speed','pressure','temp'),(20,5,1)))/3
                close(joint,seen[*key,l,r,'joint'][field])
    assert len(checks)==12
    print('criteria met:',sum(checks),'of',len(checks))
if __name__=='__main__':run()
