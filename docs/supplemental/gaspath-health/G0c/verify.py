"""Check public summaries without telemetry or GPUs. Needs NumPy and SciPy."""
from pathlib import Path
import json, math
from counterexample import main as synthetic

root=Path(__file__).resolve().parent


def read(name):
    return json.loads((root/(name+'.json')).read_text(encoding='utf8'))


def close(x,y,tol=1e-10):
    assert math.isfinite(x) and math.isfinite(y) and abs(x-y)<tol,(x,y)


def main():
    assert __debug__
    a=read('audit')
    assert a['match_tables']==3 and a['qr_max']<1e-7 and a['summary_max']<1e-10
    assert read('recheck')['max_gap']<1e-8 and read('recheck')['rows']==18
    for i,seed in enumerate((0,42,123,789)):
        c=read('control'+str(i))
        assert c.pop('tag')==seed and all(0<=x<.003 for x in c.values())
    for k,x in read('causal').items():
        if not k.startswith('zero_'):assert 0<=x<1e-8
    for r,n in zip(read('span'),(259,51,4696),strict=True):
        assert n==r['matched'] and r['segments']>=r['span']>=r['environment']>=r['shared']==r['bilateral']==0
    d=read('dynamic')
    assert d['affine_error']<1e-9 and len(d['rows'])==18
    for r in d['rows']:
        close(r['delta'],r['alt']-r['ref'])
        close(r['gain'],1-r['alt']/r['ref'])
        assert r['n']=={'active':21,'all':27}[r['scope']]
    best=[r for r in d['rows'] if (r['scope'],r['channel'],r['base'],r['model'])==('active','T','one','both')]
    assert len(best)==1
    r=best[0]
    assert r['gain']>=.03 and r['high']<0 and r['folds']>=3
    obj=read('outcomes')
    decision=obj.pop('proceed')
    passes=True
    for k,o in obj.items():
        scores=o['MAE']
        rows=o['split_vs']
        assert (o['windows'],o['segments'])==((210,21) if k=='active480' else (8719,27))
        for n,r in rows.items():
            close(r['ref'],scores[n])
            close(r['alt'],scores['split'])
            close(r['delta'],r['alt']-r['ref'])
            close(r['gain'],1-r['alt']/r['ref'])
            assert r['low']<=r['high'] and r['n']==o['segments']
        for name in ('native','split'):
            close(scores[name+'_meanerr'],sum(scores[name+s] for s in ('42','123','789'))/3)
        if k!='all480':
            for n in ['physical','common','linear','native','shift','split_meanerr','split_ensemble']:
                passes &= rows[n]['gain']>=.03 and rows[n]['high']<0
            passes &= rows['native']['folds']>=3
            passes &= all(rows['split'+s]['gain']>0 for s in ['42','123','789'])
    assert decision==passes
    print('PASS. Structural criterion:',decision)
    print(json.dumps(synthetic(),indent=2))


if __name__=='__main__':
    main()
