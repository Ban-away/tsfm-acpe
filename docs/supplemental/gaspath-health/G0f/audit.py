"""Independent OOF audit and error attribution. Reads only previously locked predictions."""
from pathlib import Path
import json,os
import numpy as np

dest=Path('runs/g0f')


def load():
    with np.load('runs/s46_codex/episodes.npz') as src, np.load(dest/'oof.npz') as data:
        sel=src['p']==0
        y=src['x'][sel,:,3].astype(float)
        y=y[:,320:].reshape(-1,30,16).mean(2)-y[:,312:320].mean(1,keepdims=True)
        g=src['g'][sel]
        assert np.array_equal(g,data['g']) and np.array_equal(src['folds'][sel],data['fold'])
        return y,g,src['active'][sel],dict(data)


def assess(Y,g,active,store):
    report=json.loads((dest/'report.json').read_text())
    legacy=json.loads(Path('runs/g0e/parts.json').read_text())
    gaps=[]
    obj={}
    def check(u,v):
        gap=abs(np.asarray(u)-v).max()
        assert gap<1.e-10,gap
        gaps.append(gap)
    for scope,z,j in [('first96',np.ones(len(g),bool),6),('active480',active,30),('all480',np.ones(len(g),bool),30)]:
        cur=report[scope]
        key,inv,n=np.unique(g[z],return_inverse=True,return_counts=True)
        boot=np.random.default_rng(4601).choice(len(n),size=(5000,len(n)))
        def group(arr):
            return np.bincount(inv,weights=np.mean(arr,axis=1))/n
        def interval(groupvalues):
            return [groupvalues.mean(),*np.percentile(groupvalues[boot].mean(1),[2.5,97.5])]
        y=Y[z,:j]
        e={name:abs(y-store[name][z,:j]) for name in cur['mae']}
        for name,v in e.items():
            check((v/n[inv,None]/j).sum()/len(n),cur['mae'][name])
        for name in ['head','shared']:
            check(cur['mae'][name],legacy[scope]['mae'][name])
        r=obj[scope]={}
        changes=[]
        for mode in ('with_head','no_head'):
            b=mode+'_base'
            p=mode+'_plus'
            step=store[p][z,:j]-store[b][z,:j]
            l=e[p]-e[b]
            opp=(y-store[b][z,:j])*step<0
            harm=(l>0)&~opp
            gain=l<0
            delta=group(l)
            changes.append(delta)
            assert not np.any((y==store[b][z,:j])&(step!=0))
            losses=group(opp*l),group(harm*l),group(gain*l)
            check(sum(losses),delta)
            check(losses[0].mean(),cur[mode]['wrong_loss'])
            check(losses[2].mean(),cur[mode]['effective_change'])
            check(interval(delta),[cur[mode]['contrast'][t] for t in ('delta','low','high')])
            records=store[mode]
            ratio=records[records[:,6]<j,2]
            check(np.median(ratio),cur[mode]['train_ratio'][2])
            v=store['v'][z,:j]
            u=store[mode+'_innovation'][z,:j]
            check(np.sqrt(group(u**2).mean()/group(v**2).mean()),cur[mode]['held_ratio'])
            r[mode]={nm:interval(vec) for nm,vec in zip(['opposite','excess','effective'],losses)}
        r['head_interaction']=interval(changes[0]-changes[1])
        r['head_minus_no_head_control']=interval(group(e['with_head_base']-e['no_head_base']))
        r['head_minus_no_head_augmented']=interval(group(e['with_head_plus']-e['no_head_plus']))
    obj.update(max_gap=max(gaps),checks=len(gaps))
    return obj


if __name__=='__main__':
    assert __debug__ and not (dest/'attribution.json').exists()
    obj=assess(*load())
    tmp=Path(os.environ['GASPATH_SCRATCH'])/'attribution.json'
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda z:z.item())+'\n')
    os.link(tmp,dest/tmp.name)
    print(obj['checks'],obj['max_gap'])
