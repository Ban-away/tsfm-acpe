"""Independent checks against original S55 metrics and stored 16s residuals."""
import csv,json
import numpy as np
from pathlib import Path
P=Path('reports/field_events01')
U=Path('runs/s55_codex')
R=Path('runs/field_events01')
metrics=list(csv.DictReader(Path('reports/s55_codex/metrics.csv').read_text().splitlines()))
limits=np.load(U/'sealed.npz')
alerts=np.load(R/'alerts.npz')['t']
a=json.loads((P/'summary.json').read_text())
days=set(alerts//86400)
cr=json.loads((P/'case.json').read_text())
assert cr['before']['n']+cr['record']['n']+cr['after']['n']==cr['n_valid'] and cr['replay_max']<.001
assert cr['n_requested']==sum(cr['requested_by_period'].values()) and cr['concurrent']['n']<=cr['record']['n']
for tag,base in [('original','episodes'),('other','offset')]:
    data=np.load(U/(tag+'.npz'));d=np.load('runs/s46_codex/'+base+'.npz')
    ii=np.flatnonzero(d['p']==2);start=d['t'][ii]
    assert np.array_equal(data['i'][data['phase']==2],ii)
    g=d['g'][ii];active=d['active'][ii]
    # Assign each second to the preceding window, then classify it by elapsed time.
    ix=np.searchsorted(start,alerts,side='right')-1
    dt=alerts-start[ix]
    history=(ix>=0)&(dt>=0)&(dt<320)
    observed=(ix>=0)&(dt>=320)&(dt<800)
    summary=a[tag]
    assert int(history.sum())==summary['history_s'] and int(observed.sum())==summary['observed_s']
    ev=np.unique(ix[observed])
    assert len(set(g[ev]))==summary['score_groups']
    assert len(set(alerts[observed]//86400))==summary['score_days']
    assert len(set(ix[observed])&set(ix[history]))==summary['in_both']
    for name,values in summary['by_model'].items():
        L=limits['bounds'][list(limits['method']).index(name),4:7]
        z=data['blocks_'+name][data['phase']==2].mean(axis=1)
        hit=(abs(z)>L).any(1)
        assert int(hit[ev].sum())==values['exposed']['alarms']
        assert abs(np.max(abs(z[ev])/L)-values['exposed']['peak'])<1e-9
        for subset,keep in [('all',np.ones(len(ii),bool)),('active',active)]:
            v=values[subset]
            def average(a):
                return np.mean([a[keep&(g==k)].mean() for k in np.unique(g[keep])])
            assert abs(average(hit)-v['bg'])<1e-10
            def extra(x):
                up=abs(z[:,2]+x*(481/960))>L[2]
                down=abs(z[:,2]-x*(481/960))>L[2]
                return average((~hit)*(up.astype(float)+down.astype(float))*.5)
            for x,y in v['added'].items():assert abs(extra(float(x))-y)<1e-10
            u=v['mdo80_infimum']
            if u is None:assert 1-v['bg']<.8
            else:assert extra(u-1e-7)<.8 and extra(u+1e-7)>=.8
            ref,=[m for m in metrics if m['model']==name and m['subset']==subset and m['clock']==tag]
            assert abs(extra(1)-float(ref['rampT']))<1e-10
print('PASS: clock intersections, thresholded residuals, 40 amplitude results and 8 sensitivity boundaries')
