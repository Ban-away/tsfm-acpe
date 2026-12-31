"""Independent ordered-versus-public check using window weights and distances only."""
from pathlib import Path
import json,numpy as np,os

def run():
    b=Path('runs/g0e')
    assert __debug__ and b.resolve()==Path.cwd()/b and not (b/'recheck.json').exists()
    d=json.loads((b/'parts.json').read_text())
    with np.load('runs/s46_codex/episodes.npz') as a, np.load('runs/g0d/pred0.npz') as f, np.load(b/'heads.npz') as h:
        i=a['p']==0
        g=a['g'][i]
        assert np.array_equal(g,f['g']) and np.array_equal(g,h['g'])
        folds=a['folds'][i]
        assert np.array_equal(folds,f['fold']) and np.array_equal(folds,h['fold'])
        active=a['active'][i]
        T=a['x'][i,:,3].astype('float64')
        truth=T[:,320:].reshape(-1,30,16).mean(2)-T[:,312:320].mean(1,keepdims=True)
        v=dict(shared=f['shared'],native=f['native'],ordered=f['ordered'],head=h['head'])
    discrepancies=[]
    def diff(a,c):discrepancies.append(np.max(np.abs(np.asarray(a)-c)))
    for name,sel,end in [('first96',np.ones(len(g),bool),6),('active480',active,30),('all480',np.ones(len(g),bool),30)]:
        report=d[name]
        ids,ix,n=np.unique(g[sel],return_inverse=True,return_counts=True)
        weights=1/(n[ix,None]*end*len(n))
        yy=truth[sel,:end]
        xx={key:y[sel,:end] for key,y in v.items()}
        for key in xx:diff(np.sum(weights*abs(xx[key]-yy)),report['mae'][key])
        ref=xx['shared']
        for key in ('ordered','head','native'):
            a=xx[key]
            sig=(a-ref)
            away=((yy<ref)&(a>ref))|((yy>ref)&(a<ref))
            loss=np.abs(a-yy)-np.abs(ref-yy)
            excess=(loss>0)&~away&(ref!=yy)
            for cls,mask in [('wrong',away),('harmful_cross',excess),('effective',loss<0)]:
                row=report['decomp'][key][cls]
                assert row['blocks']==int(mask.sum())
                diff((weights*mask).sum(),row['rate'][0])
                diff((weights*mask*loss).sum(),row['contrib'][0])
        boot=np.random.default_rng(4601).choice(len(n),size=(5000,len(n)))
        for key in ('native','shared'):
            delta=np.abs(xx['head']-yy)-np.abs(xx[key]-yy)
            grouped=np.array([delta[g[sel]==k].mean() for k in ids])
            diff(np.percentile(grouped[boot].mean(1),[2.5,97.5]),report['head_vs'][key]['delta'][1:])
    assert max(discrepancies)<1e-10
    obj=dict(max_absolute_gap=float(max(discrepancies)),statistics=len(discrepancies))
    tmp=Path(os.environ['GASPATH_SCRATCH'])/'recheck.json'
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    os.link(tmp,b/tmp.name)
    print(obj)

if __name__=='__main__':run()
