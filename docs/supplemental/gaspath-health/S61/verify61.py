"""Check the public aggregate tables against S54 and reconstruct the prespecified decisions."""
import csv
from pathlib import Path
D=Path(__file__).resolve().parent
old=D.parent/'S54'
if not old.exists():old=D.parent/'s54_codex'
def load(p,n):
    with p.open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==n
    return rows
def close(x,y):assert abs(float(x)-float(y))<1e-8,(x,y)
def run():
    assert __debug__
    stamps=load(D/'checks.csv',16)
    assert len({(z['clock'],z['model'],z['branch']) for z in stamps})==16
    for z in stamps:
        assert int(z['windows'])==dict(original=17897,other=17840)[z['clock']]
        assert max(float(z[k]) for k in ('native','identity','placebo'))<.003
    ref={(z['clock'],z['condition'],z['control']):z for z in load(old/'effects.csv',252)}
    data={}
    modes=['P','E','R']
    records=load(D/'effects.csv',720)
    if (D/'middle.csv').exists():
        qa=load(D/'middle_checks.csv',8)
        assert len({(z['clock'],z['model']) for z in qa})==8
        assert max(float(z['native']) for z in qa)<.003
        records+=load(D/'middle.csv',240)
        modes.append('M')
    for z in records:
        key=tuple(z[k] for k in ('clock','condition','control','mode','channel'))
        assert key not in data
        data[key]=z
        r=ref[key[:3]]
        assert (r['windows'],r['groups'])==(z['windows'],z['groups'])
        if key[-1]=='joint':
            close(z['base'],r['pretrained']);close(z['random_base'],r['baseline'])
        close(float(z['changed'])-float(z['base']),z['cost'])
        close(float(z['random_changed'])-float(z['random_base']),z['random_cost'])
        close(float(z['cost'])-float(z['random_cost']),z['interaction'])
        close(1-float(z['base'])/float(z['changed']),z['reduction'])
        for pref in ('','int_'):
            u=[float(z[pref+j]) for j in ('wide_lo','lo','hi','wide_hi')]
            assert u==sorted(u)
    for (*head,mode,ch),z in data.items():
        if ch=='joint':
            for k in ['base','changed','cost','random_cost','interaction']:
                close(z[k],sum(float(data[*head,mode,c][k])/v for c,v in zip(['speed','pressure','temp'],[20,5,1]))/3)
        if head[2]=='rand_mean':
            for k in ('random_base','random_changed','interaction'):
                close(z[k],sum(float(data[*head[:2],a,mode,ch][k]) for a in ('rand42','rand123','rand789'))/3)
    for mode in modes:
        tests=[]
        for case in ('first96','active480'):
            for tag in ('original','other'):
                def fetch(k):return data[tag,case,k,mode,'joint']
                a,b=fetch('rand_mean'),fetch('rand_ensemble')
                sign=min(float(fetch('rand'+str(j))['interaction']) for j in [42,123,789])>0
                def passed(prefix):
                    return sign and float(a['reduction'])>=.03 and min(float(a[prefix+'lo']),float(a['int_'+prefix+'lo']),float(b['int_'+prefix+'lo']))>0
                tests.append((passed(''),passed('wide_')))
                print(mode,case,tag,'reduction %',round(100*float(a['reduction']),4),'seed direction',sign,tests[-1])
        print(mode,'conditions meeting 95%, 97.5% checks',*[sum(x) for x in zip(*tests)])
if __name__=='__main__':run()
