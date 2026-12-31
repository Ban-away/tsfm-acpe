"""Prespecified segment-level comparison. Read only the locked development predictions."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.append('reports/g0c')
from common import archive,blocks
from physics import compare

root=Path('runs/g0d')
seeds=(42,123,789)
refs=('native','linear','outside','shared','history','physical','ordered_ensemble','ordered_meanerr')


def assess(y,nets,g,f,z,j):
    keys,inv,cnt=np.unique(g[z],return_inverse=True,return_counts=True)
    folds=np.array([f[g==i][0] for i in keys])
    assert set(folds)==set(range(4))
    def group(loss):
        return np.bincount(inv,weights=loss[z])/cnt
    mae={m:group(abs(t[:,:j]-y[:,:j]).mean(1)) for m,t in nets.items()}
    for m in ['native','ordered']:
        mae[m+'_meanerr']=np.mean([mae[m+str(i)] for i in seeds],axis=0)
    vs={m:compare(v,mae['ordered'],keys,folds) for m,v in mae.items() if m!='ordered'}
    # Cross-check segment weighting and intervals using the resampled segment multiplicities.
    draws=np.random.default_rng(4601).choice(len(keys),size=(5000,len(keys)))
    W=np.array([np.bincount(a,minlength=len(keys)) for a in draws])/len(keys)
    yy=y[z,:j]
    delta={}
    for m,t in nets.items():
        l=abs(t[z,:j]-yy).mean(1)
        assert abs((l/cnt[inv]).sum()/len(keys)-mae[m].mean())<1.e-10
        delta[m]=np.array([l[inv==k].mean() for k in range(len(keys))])
    for typ in ['native','ordered']:
        delta[typ+'_meanerr']=np.mean([delta[typ+str(i)] for i in seeds],axis=0)
    for m,info in vs.items():
        d=delta['ordered']-delta[m]
        assert np.max(abs(np.quantile(W@d,[.025,.975])-[info['low'],info['high']]))<1.e-10
    interaction=compare(mae['ordered_meanerr']-mae['native_meanerr'],
                        mae['ordered']-mae['native'],keys,folds)
    del interaction['gain']
    pass_checks={m:bool(vs[m]['gain']>=.03 and vs[m]['high']<0) for m in refs}
    pass_checks.update(folds=bool(vs['native']['folds']>=3),
                       seed_direction=all(vs['ordered'+str(i)]['gain']>0 for i in seeds),
                       interaction=bool(interaction['high']<0))
    gap={m:group(abs(nets[m][:,:j]-nets['ordered'][:,:j]).mean(1)).mean()
         for m in ('native','linear','outside')}
    return dict(windows=int(z.sum()),segments=len(keys),MAE={m:v.mean() for m,v in mae.items()},
                ordered_vs=vs,interaction=interaction,mean_abs_prediction_gap=gap,
                tests=pass_checks,pass_scope=all(pass_checks.values()))


def main():
    assert __debug__ and root.resolve()==Path.cwd()/root and not (root/'outcomes.json').exists()
    x,g,f,active,c=archive()
    y=blocks(x[:,320:,3]-x[:,312:320,3].mean(1,keepdims=True))
    assert y.shape==(8719,30) and len(set(g))==27 and active.sum()==210 and len(set(g[active]))==21
    assert all(len(set(f[g==i]))==1 for i in set(g))
    nets={}
    for j,s in enumerate((0,*seeds)):
        audit=json.loads((root/f'worker{j}.json').read_text())
        assert audit['seed']==s and audit['qr']<1e-6 and audit['replay']<.003
        assert audit['zero']<1e-7 and audit['base_gap']<1e-8
        with np.load(root/f'pred{j}.npz') as v:
            assert v['seed']==s and np.array_equal(v['g'],g) and np.array_equal(v['fold'],f)
            names=set(v.files)-{'g','fold','seed'}
            assert names==({'native','ordered'} if s else {'physical','shared','history','native','ordered','linear','outside'})
            for name in sorted(names):
                assert v[name].shape==y.shape and np.isfinite(v[name]).all()
                nets[name+(str(s) if s else '')]=v[name]
    for m in ['native','ordered']:
        nets[m+'_ensemble']=np.mean([nets[m+str(s)] for s in seeds],axis=0)
    allz=np.ones(len(g),bool)
    scores={key:assess(y,nets,g,f,mask,time) for key,mask,time in
            [('first96',allz,6),('active480',active,30),('all480',allz,30)]}
    scores['proceed']=all(scores[k]['pass_scope'] for k in ('first96','active480'))
    text=json.dumps(scores,indent=2,allow_nan=False,default=lambda k:k.item())
    with (root/'outcomes.json').open('x') as stream: stream.write(text+'\n')
    print('all checks passed, proceed =',scores['proceed'])


if __name__=='__main__': main()
