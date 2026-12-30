"""Audit the original S47 supervision and the original S51 fold-held-out design, before fitting."""
from common52 import *
from split45 import apply

def main():
    guard=lock('prepare')
    if (R/'prepared.npz').exists():
        ready()
        print('PREPARED cached')
        return
    prior.ready()
    assert old.sig(D/'protocol.md')==protocol
    a=prior.fit_data()
    d,b=(old.sample(t) for t in tags)
    fit_ids=ref.check_partition(d,b)
    assert np.array_equal(fit_ids,a['fit'])
    for data,t in ((d,'original'),(b,'other')):select(data,t)
    del data,b
    g=a['g'];f=a['fold']
    assert np.array_equal(g,d['g'][fit_ids]) and np.array_equal(f,d['folds'][fit_ids])
    d={k:d[k][fit_ids] for k in ('x','driver','c')}
    hist=d['x'][:,:320,1:]-d['driver'][:,:320]
    y=(d['x'][:,320:,1:]-d['driver'][:,320:]).reshape(len(g),30,16,3).mean(2)
    assert np.array_equal(hist,a['h']) and abs(y-a['y']).max()<.001
    with np.load('runs/s36_codex/bench.npz') as s:base=s['g'][s['p']==0]
    grp=np.unique(base)
    assert len(grp)==28 and set(g)<=set(grp) and np.array_equal(np.searchsorted(grp,g)%4,f)
    with np.load('runs/s45_codex/path.npz') as p:knots,coef=p['K'],p['B']
    audit=pd.read_csv(old.D/'sanity.csv')
    assert len(audit)==5 and audit.intersection.max()==0 and audit.map_error.max()<1.e-8
    results=[];seen=np.zeros(len(g),int)
    for k in range(4):
        tr=np.flatnonzero(f!=k);te=np.flatnonzero(f==k)
        src=base[(np.searchsorted(grp,base)%4)!=k]
        assert len(src)==audit.map_windows.iloc[k] and not set(src)&set(g[te])
        assert not set(g[te])&set(g[tr]) and set(g[tr])<=set(src)
        w=np.empty_like(d['driver'])
        for start in range(0,len(g),192):
            ix=np.arange(start,min(start+192,len(g)))
            w[ix]=apply(d,ix,knots[k],coef[k])
        u=d['x'][:,:320,1:]-w[:,:320]
        target=(d['x'][:,320:,1:]-w[:,320:]).reshape(len(g),30,16,3).mean(2)
        h0,y0,g0=training(k,a)
        assert np.array_equal(g[tr],g0)
        gaps=[abs(h0-u[tr]).max(),abs(y0-target[tr]).max(),
              abs(a['h'][te]-u[te]).max(),abs(a['y'][te]-target[te]).max()]
        assert max(gaps)<.001
        seen[te]+=1
        results.append([k,len(tr),len(te),len(set(g[tr])),len(set(g[te])),len(src),len(set(src)),0,0,*gaps])
        print('fold OK',k,len(tr),len(te),max(gaps),flush=True)
    assert np.all(seen==1)
    write('partition',results,'fold train_windows target_windows train_groups target_groups map_windows map_groups overlap map_overlap history_error target_error held_history_error held_target_error')
    save(R/'prepared.npz',source=source(),target=y,
          checkpoint=old.sig(Path('models/chronos-2/model.safetensors')),
          data=old.sig(old.O/'episodes.npz',old.O/'offset.npz'))
    ready()
    print('PREPARED',len(g),len(set(g)),flush=True)
if __name__=='__main__':main()
