"""Descriptive attribution after the registered stop. No fitting, new targets or selected folds."""
import numpy as np, json, csv
from pathlib import Path
D=Path('reports/balance01');R=Path('runs/balance01')
assert __debug__ and not json.loads((D/'audit.json').read_text())['passed']
a=np.load('runs/s46_codex/episodes.npz');fit=a['p']==0
g=a['g'][fit];z=np.load(R/'sample.npz')['h'][:,1]
s=(z[:,0]+z[:,1])/2;f=z[:,2];b=z[:,3];u=z[:,4]
ids,inv,cnt=np.unique(g,return_inverse=True,return_counts=True)
def avg(y):return np.bincount(inv,weights=y.reshape(len(g),-1).mean(1))/cnt
def spread(x):
    m=avg(x);within=avg((x-m[inv])**2).mean()
    return [float(a) for a in (m.mean(),m.std(),np.sqrt(within))]
di={'n':len(g),'rear_gt_front':int((b>f).sum()),'same':int((b==f).sum()),'gap_min_abs':float(abs(b-f).min())}
if (b!=f).all():
    w=(u-f)/(b-f)
    H=(b+f)/2-s
    assert np.allclose(u-s,H+(w-.5)*(b-f),atol=1.e-10,rtol=0)
    di.update(index=spread(w),index_q=np.percentile(w,[5,50,95]).tolist(),
              H=spread(H),mix=spread(u-s),correction=spread(u-s-H))
(D/'mix.json').write_text(json.dumps(di,indent=2)+'\n')
masks={'all':np.ones(len(g),bool),'active':a['active'][fit]}
results=[]
for row in csv.DictReader((D/'effects.csv').open()):
    key=row['method'];j=masks[row['scope']]
    x=np.full((len(g),30),np.nan);y=x.copy()
    for k in range(4):
        t=np.load(R/f'out{k}.npz')
        x[t['te']]=t[key];y[t['te']]=t[key+'H']
    A=x[j];B=y[j];d=A-B
    seg,i,n=np.unique(g[j],return_inverse=True,return_counts=True)
    def mean(y):return np.bincount(i,weights=y.mean(1))/n
    stable=mean(d)[i,None]
    varying=d-stable
    assert abs(mean(varying)).max()<1.e-9
    # Average over both orders for adding the constant and varying components.
    v0,v1,v2,v12=[mean(abs(err)) for err in (A,A-stable,A-varying,B)]
    dc=(v0-v1+v2-v12)/2
    ac=(v0-v2+v1-v12)/2
    assert abs((dc+ac).mean()-float(row['gain']))<1.e-10
    assert np.max(abs(dc+ac-(v0-v12)))<1.e-10
    idx=np.random.default_rng(4601).integers(len(n),size=(5000,len(n)))
    point=lambda d:np.quantile(d[idx].mean(1),[.025,.975])
    dlo,dhi=point(dc);alo,ahi=point(ac)
    results.append(dict(scope=row['scope'],method=key,mean_gain=(dc+ac).mean(),
          segment=dc.mean(),seg_lo=dlo,seg_hi=dhi,within=ac.mean(),within_lo=alo,within_hi=ahi,
          seg_mean_share_of_correction_energy=np.mean(mean(stable**2))/mean(d**2).mean()))
with (D/'attribution.csv').open('w',newline='') as out:
    writer=csv.DictWriter(out,fieldnames=list(results[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(results)
