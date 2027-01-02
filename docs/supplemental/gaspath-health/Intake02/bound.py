"""Post-result diagnosis only. Fixed prediction arrays. No retraining, rescaling, choice of lags or new outcomes."""
from pathlib import Path
import numpy as np, csv
D=Path('reports/intake02')
R=Path('runs/intake02')
s=np.load('runs/s46_codex/episodes.npz')
fit=s['p']==0
keep=s['active'][fit]
g=s['g'][fit][keep]
ids=np.unique(g)
assert __debug__ and len(ids)==21 and len(g)==210
boot=np.random.default_rng(4601).integers(len(ids),size=(5000,len(ids)))
def avg(x):return np.array([x[g==i].mean() for i in ids])
def interval(x):return np.quantile(x,[.025,.975])
def sums(x):return x[boot].mean(1)
rows=[]
for ref in csv.DictReader((D/'effect.csv').open()):
    if ref['scope']!='active':continue
    name=ref['design']
    a=np.full((len(keep),30),np.nan);b=a.copy();signs=[]
    for k in range(4):
        with np.load(R/f'res{k}.npz') as p:
            a[p['te']]=p[name];b[p['te']]=p[name+'plus']
            signs.extend(p['beta'+name+'plus'][:,-1])
    base=a[keep];new=b[keep]
    size=abs(base-new)
    assert np.isfinite(base+new).all() and len(signs)==120
    # min_{-size <= correction <= size}|base-correction|
    # Equivalent to clipping, a pointwise majorization, never a candidate forecast.
    best=abs(base-np.clip(base,-size,size))
    room=np.minimum(size,abs(base))
    assert np.allclose(best,abs(base)-room) and np.all(best<=abs(new)+1e-10)
    l=avg(abs(base));d=l-avg(abs(new));m=avg(room)
    assert abs(d.mean()-float(ref['net']))<1e-10
    lo,hi=interval(100*sums(d)/sums(l))
    bl,bh=interval(100*sums(m)/sums(l))
    gl,gh=interval(sums(d-.03*l))
    rows.append(dict(design=name,required_kpa=.03*l.mean(),avg_change_kpa=avg(size).mean(),
        observed_pct=100*d.mean()/l.mean(),post_lo=lo,post_hi=hi,
        margin_kpa=(d-.03*l).mean(),margin_lo=gl,margin_hi=gh,
        upper_at_fixed_magnitude_pct=100*m.mean()/l.mean(),upper_post_lo=bl,upper_post_hi=bh,
        negative_coef=int(sum(np.asarray(signs)<0)),total_coef=len(signs)))
with (D/'bound.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)

# Algebraic interaction of the already-saved pressure errors, not an extra gate.
# Positive = adding total drop helps more with frozen output present.
def mae(key):
    z=np.full((len(keep),30),np.nan)
    for k in range(4):
        with np.load(R/f'res{k}.npz') as p:z[p['te']]=p[key]
    return avg(abs(z[keep]))
q=[]
for cond in ('B','C'):
    r,t,rp,tp=[mae(x+cond+s) for s in ('','plus') for x in ('R','T')]
    gap=(t-tp)-(r-rp)
    assert np.allclose(gap,(rp-tp)-(r-t))
    lo,hi=interval(sums(gap))
    q.append(dict(condition=cond,dp_effect_T_kpa=(t-tp).mean(),dp_effect_R_kpa=(r-rp).mean(),
          T_minus_R_increment_kpa=gap.mean(),post_lo=lo,post_hi=hi,
          R_minus_T_kpa=(r-t).mean(),Rplus_minus_Tplus_kpa=(rp-tp).mean()))
with (D/'contrast.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(q[0]),lineterminator='\n')
    w.writeheader();w.writerows(q)
