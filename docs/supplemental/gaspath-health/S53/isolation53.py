"""Metadata only. Check the extra source segment of the power map against both clocks."""
from common53 import *

def main():
    ready()
    with np.load('runs/s36_codex/bench.npz') as f:
        src=np.unique(f['g'][f['p']==0])
    with np.load(old.O/'episodes.npz') as a,np.load(old.O/'offset.npz') as b:
        p,g,t,f=a['p'],a['g'],a['t'],a['folds']
        og,ot,op=b['g'],b['t'],b['p']
    assert np.all(op>=2)
    assert len(src)==28 and set(g[p==0])<=set(src)
    assert set(g[p==2])==set(og[op==2])
    assert (t[p==0].max()+800<=t[p==1].min() and
            t[p==1].max()+800<=min(t[p>=2].min(),ot.min()))
    minimum=int(np.diff(np.sort(np.r_[t,ot])).min())
    assert minimum>=800
    a=dataset()
    assert np.array_equal(a['fit'],np.flatnonzero(p==0))
    assert np.array_equal(a['g'],g[p==0]) and np.array_equal(a['fold'],f[p==0])
    cal=set(g[p==1])
    test=set(g[p>=2])|set(og)
    assert not (cal&test)
    rows=[]
    for k in range(5):
        tr=set(g[(p==0)&(f!=k)])
        power=set(src)-set(src[k::4]) if k<4 else set(src)
        held=set(g[(p==0)&(f==k)])
        assert tr<=power and len(held|tr)==27
        assert not ((held|cal|test)&power)
        rows.append((k,len(power),len(tr),len(held),len(cal),len(test),len(held&tr),len(held&power),
                     len(power&cal),len(power&test),len(tr&test),len(cal&test),minimum-800))
    write('isolation',rows,'fold source_groups fit_groups held_groups cal_groups combined_late_groups held_fit held_source source_cal source_late fit_late cal_late min_gap_seconds')
    print('Source groups and chronological isolation verified')

if __name__=='__main__':main()
