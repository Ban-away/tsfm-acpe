"""Bookkeeping using only pre-cutoff response deviations. No inference, thresholds or labels."""
import numpy as np
import common54 as s
from pathlib import Path
import csv
def audit():
    rows=[]
    E=np.arange(320).reshape(4,80)[[2,1,0,3]].flatten()
    R=np.r_[np.arange(240),np.arange(319,239,-1)]
    p=np.array([80,160,240])
    assert np.array_equal(E[240:],np.arange(240,320))
    assert np.array_equal(R[:240],np.arange(240))
    for tag in s.tags:
        d=s.old.sample(tag)
        ix=s.select(d,tag)
        a=s.inputs(d,ix).astype('float64')
        assert a.shape==(len(ix),320,3)
        g=d['g'][ix]
        long=d['p'][ix]==2
        for mode,order in [('E',E),('R',R)]:
            h=a[:,order]
            assert np.array_equal(h[:,order],a)
            avg=lambda v:v.reshape(len(v),64,5,3).mean(2)
            coarse=np.arange(64).reshape(4,16)
            if mode=='E': coarse=coarse[[2,1,0,3]]
            else:coarse[3]=coarse[3,::-1].copy()
            assert np.allclose(avg(h),avg(a)[:,coarse.flatten()],rtol=1e-11,atol=1e-11)
            assert np.allclose(a.mean(1),h.mean(1),atol=1e-10,rtol=1e-11)
            assert np.allclose(a.var(1),h.var(1),atol=1e-10,rtol=1e-11)
            assert np.array_equal(a[:,240:],h[:,240:]) if mode=='E' else np.array_equal(a[:,:240],h[:,:240])
            # Diagnostic jumps if raw input were reordered. R does not actually run a spliced input.
            pts=p if mode=='E' else p[-1:]
            for case,m in [('long',long),('active',long & d['active'][ix])]:
                def ag(x):return s.old.by(x[m],g[m]).mean(0)
                metrics=[ag(abs(t[:,pts]-t[:,pts-1]).mean(1)) for t in (a,h)]
                metrics+=[ag(abs(h[:,-1]-a[:,-1])),ag(abs(h[:,-16:]-a[:,-16:]).mean(1))]
                for j,ch in enumerate(s.channels[:3]):
                    rows.append([tag,case,mode,ch,m.sum(),len(set(g[m])),*[float(mt[j]) for mt in metrics]])
    p=Path('reports/s61_codex/history.csv')
    with p.open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('clock condition content channel windows groups natural_join hypothetical_join endpoint_change last16_change'.split())
        w.writerows(rows)
if __name__=='__main__':audit()
