"""Post-hoc allocation in the frozen S54/G0i design. No network calls."""
from pathlib import Path
import fcntl, json, os
import numpy as np
from project import (D as parent, T, keys, FAMS, SEEDS, CH, SCALE, cuts,
                     old, s, sig, check, audit, freeze, projected)

D = Path('runs/g0j')
F = ('fine', 'slow')
tags = ('original', 'other')
prior = json.loads((parent/'report.json').read_text())


def recover(tag, params, src):
    """Only the branch split is missing from the private G0i partition."""
    d = s.old.sample(tag)
    i = s.select(d, tag)
    assert np.array_equal(i, np.flatnonzero(d['p'] >= 2))
    active = np.ptp(d['x'][i,312:,0].astype(float),axis=1) > d['cut']
    assert np.array_equal(active, d['active'][i])
    take = active & (d['p'][i] == 2)
    group, e = src[tag+'_g'], src[tag+'_e']
    assert np.array_equal(group, d['g'][i][take])
    assert (len(group),len(np.unique(group))) == ((533,30) if tag=='original' else (504,29))
    with np.load(old.R/(tag+'.npz')) as store:
        assert str(store['src']) == sig()
        assert np.array_equal(i, store['i'])
        assert np.array_equal(active, store['active'])
        check('baseline', e, store['blocks_tail'][take])
    x = d['x'][i].copy()
    x[:,320:,1:] = 0
    v = d['driver'][i]
    h = x[:,:320,1:]-v[:,:320]
    assert np.array_equal(h,s.inputs(d,i)) and not x[:,320:,1:].any()
    a,l,z,q,_ = s.pieces(dict(x=x,driver=v,c=d['c'][i]))
    proj = projected(dict(a=a,long=l,z=z,v=q,h=h),take,params)
    out = {}
    for k,m in enumerate(keys):
        net = s.fixed_net(tag,i,m)[:,take].transpose(1,2,3,0).astype(float)
        beta = s.readfit(m)['beta'][:,:,62:].transpose(1,0,2)
        assert net.shape==(len(group),30,3,2) and beta.shape==(30,3,2)
        parts = (net[None]-proj[...,k])*beta
        P,N = src[tag+'_'+m]
        check('branch_sum',parts.sum(-1),N)
        out[m] = np.stack((P,parts[...,0],parts[...,1]),axis=1)
    return group, e, out


def average(z):
    return {k:np.mean([x[k] for x in z],axis=0) for k in z[0]}


def scorer(n):
    draws = np.random.default_rng(4601).integers(n,size=(5000,n))
    W = np.stack([np.bincount(i,minlength=n) for i in draws])/n
    def ci(x):
        assert x.shape==(n,4) and np.isfinite(x).all()
        lo,hi = np.percentile(W@x,[2.5,97.5],axis=0)
        check('resample',np.array([lo[2],hi[2]]),
              np.quantile(x[:,2][draws].mean(axis=1),[.025,.975]))
        return np.stack([x.mean(0),lo,hi],axis=1)
    return ci


def table(terms,ci):
    result = {ch:{} for ch in CH}
    for k,x in terms.items():
        for j,row in enumerate(ci(x)):
            result[CH[j]][k]=row.tolist()
    return result


def decisions(c):
    result = {}
    for fam in FAMS:
        seeds = [fam+str(i) for i in SEEDS]
        summaries = [fam+'_ensemble',fam+'_mean']
        result[fam] = {k:dict(
            positive_seeds=sum(c[m]['temp'][k][0]>0 for m in seeds),
            positive_intervals=sum(c[m]['temp'][k][1]>0 and c[m]['temp'][k][0]>0
                                   for m in summaries)) for k in F}
    return result


def score(tag,idx,g,e,parts):
    ref = prior[str(cuts[idx])][tag]
    assert all(x['net'] for x in ref['verdict'].values())
    groups = np.unique(g)
    ci = scorer(len(groups))
    def pool(x):
        a = np.stack([x[g==k].mean((0,1)) for k in groups])
        return np.column_stack((a,(a/SCALE).mean(1)))
    def evaluate(arr):
        P,f,z = arr
        base,extra = abs(e),abs(e-P)
        full = abs(e-P-f-z)
        def calc(B):
            start = abs(e-B)
            return .5*(start-abs(e-B-f)+abs(e-B-z)-abs(e-B-f-z)),\
                   .5*(start-abs(e-B-z)+abs(e-B-f)-abs(e-B-f-z))
        a,b = calc(0.)
        c,d = calc(P)
        first,last = base-abs(e-f-z), extra-full
        check('order_first',a+b,first)
        check('order_last',c+d,last)
        cf,cs = .5*(a+c),.5*(b+d)
        check('allocation',cf+cs,.5*(first+last))
        return dict(fine=pool(cf),slow=pool(cs),N=pool(.5*(first+last)),mae=pool(full),
                    last_fine=pool(abs(e-P-z)-full),last_slow=pool(abs(e-P-f)-full),
                    magnitude_fine=pool(abs(f)),magnitude_slow=pool(abs(z)))
    res = {m:evaluate(x[idx]) for m,x in parts.items()}
    for fam in FAMS:
        names = [fam+str(i) for i in SEEDS]
        res[fam+'_ensemble']=evaluate(np.mean([parts[m][idx] for m in names],axis=0))
        res[fam+'_mean']=average([res[m] for m in names])
    models,contrasts,diffs = {},{},{}
    for m,t in res.items():
        models[m]=row=table(t,ci)
        for j,ch in enumerate(CH):
            for key in ('N','mae'):
                check('g0i_model',row[ch][key],ref['models'][m][ch][key])
        if m==T: continue
        diff={k:res[T][k]-t[k] for k in t if k!='mae'}
        diff['G']=t['mae']-res[T]['mae']
        check('paired',diff['fine']+diff['slow'],diff['N'])
        diffs[m]=diff
        contrasts[m]=row=table(diff,ci)
        for j,ch in enumerate(CH):
            for key in ('N','G'):
                check('g0i_contrast',row[ch][key],ref['contrasts'][m][ch][key])
    verdict = decisions(contrasts)
    return dict(groups=len(groups),windows=len(g),models=models,contrasts=contrasts,
                verdict=verdict), (groups,diffs)


def movement(cut,a,b):
    shared,i,j = np.intersect1d(a[0],b[0],return_indices=True)
    assert len(shared)==29
    ci = scorer(len(shared))
    result = {}
    for m,x in a[1].items():
        u,v,n = [b[1][m][k][j]-x[k][i] for k in ('fine','slow','N')]
        check('shift', u+v,n)
        check('squares',u*u+v*v+2*u*v,n*n)
        z = table(dict(fine_change=u,slow_change=v,N_change=n,
                       fine_ms=u*u,slow_ms=v*v,cross=2*u*v,total_ms=n*n),ci)
        for k,ch in enumerate(CH):
            prod = (u*v)[:,k]
            z[ch].update(same=int(sum(prod>0)),opposite=int(sum(prod<0)),zero=int(sum(prod==0)))
            p=prior[cut]['clock_change']['contrasts'][m][ch]['N']
            check('g0i_match',z[ch]['N_change'],[p['matched'],*p['matched_ci']])
        result[m]=z
    return dict(shared=len(shared), contrasts=result)


def main():
    lock=(D/'split.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert __debug__ and not (D/'report.json').exists()
    results={}
    with np.load(parent/'partition.npz') as archive:
        assert str(archive['stamp'])==s.old.sig('reports/g0i/project.py',
                                               'reports/g0i/protocol.md',s.R/'frozen.npz')
        params=freeze()[:3]
        inputs={tag:recover(tag,params,archive) for tag in tags}
    for idx,r in enumerate(cuts):
        cut=str(r)
        result=results[cut]={}
        pairs=[]
        for tag in tags:
            result[tag],p=score(tag,idx,*inputs[tag])
            pairs.append(p)
        result['movement']=movement(cut,*pairs)
        vs=[result[tag]['verdict'][fam][k] for tag in tags for fam in FAMS for k in F]
        result['pass']=all(v['positive_seeds']==3 and v['positive_intervals']==2 for v in vs)
    results['checks']=dict(audit)
    results['advance']=all(results[str(r)]['pass'] for r in cuts)
    tmp=Path(os.environ['GASPATH_SCRATCH'])/'report.json'
    tmp.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    os.link(tmp,D/'report.json')
    print('done', results['advance'],dict(audit))


if __name__=='__main__':
    main()
