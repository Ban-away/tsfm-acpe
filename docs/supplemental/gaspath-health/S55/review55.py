"""Independent checks. Use sorted weighted order statistics and directional margins.
Replay the 480 physical additions before averaging for the three diagnostic arms.
All inputs and event arrays remain on the host.
"""
from common55 import *

def quant(x,g):
    order=np.argsort(x,kind='stable')
    seg,idx,count=np.unique(g,return_inverse=True,return_counts=True)
    mass=np.cumsum(1./count[idx[order]])/len(seg)
    return x[order[np.searchsorted(mass,.99)]]

def check_cal():
    df=csv(D,'limits').set_index('model',verify_integrity=True)
    bounds={}
    errors=[]
    with np.load(R/'sealed.npz') as z:
        g=z['g']
        with np.load(old.O/'episodes.npz') as d:
            assert np.array_equal(z['i'],calix(d)) and np.array_equal(g,d['g'][z['i']])
        for m in names+ens:
            w=abs(z[m])
            L=np.array([quant(a,g) for a in w.T])
            high=(w/L).max(1);b=quant(high,g)
            flag=high>b
            share=np.mean([flag[g==k].mean() for k in set(g)])
            v=np.r_[L,b,L*b,share]
            delta=abs(df.loc[m].to_numpy(float)-v).max()
            assert delta<1e-8 and share<=.01+1e-12
            assert abs(z['bounds'][list(z['method']).index(m)]-v).max()<1.e-8
            if m in ens:
                assert np.max(abs(z[m]-np.mean([z[m.split('_')[0]+str(k)] for k in seeds],0)))<1.e-10
            bounds[m]=L*b
            errors.append(delta)
    return bounds,max(errors)

def event(z,b,r):
    flagged=np.abs(z)>b
    fail=flagged.any(1)
    hits=[];reached=[];blocked=[]
    if r is not None:assert np.array_equal(r.mean(1),z)
    for pattern in (np.ones(480),np.arange(1,481)/480.):
        addition=pattern.reshape(30,16).mean(1)[:,None]*amp
        sides=[]
        for direction in (1,-1):
            dist=b-direction*z
            met=dist<pattern.mean()*amp
            if r is not None:
                direct=(direction*(r+direction*addition).mean(1)>b)
                assert np.array_equal(met,direct)
            sides.append(met)
        prob=np.stack(sides).mean(0)
        reached.append(prob)
        lost=prob*fail[:,None]
        blocked.append(lost)
        hits.append(prob-lost)
    return np.column_stack([fail,*hits,np.abs(z),flagged,*reached,*blocked])

def review(tag,B,cal_error):
    met=csv(D,'metrics').set_index(['clock','subset','model'],verify_integrity=True)
    diff=csv(D,'contrasts').set_index(['clock','subset','control','metric'],verify_integrity=True)
    gap=csv(D,'distance').set_index(['clock','subset','model','channel'],verify_integrity=True)
    with np.load(R/(tag+'.npz')) as f:
        g=f['g'];p=f['phase'];active=f['active']
        with np.load(old.O/('episodes.npz' if tag=='original' else 'offset.npz')) as d:
            i=np.flatnonzero(d['p']>=2)
            assert np.array_equal(i,f['i']) and np.array_equal(g,d['g'][i])
            assert np.array_equal(p,d['p'][i])
            assert np.array_equal(active,np.ptp(d['x'][i,312:,0].astype(float),axis=1)>d['cut'])
        values={}
        for m in names+ens:
            r=f['blocks_'+m] if m in (pre,'tail','tcn_ensemble') else None
            z=f[m]
            if m in ens:
                assert abs(z-np.mean([f[m.split('_')[0]+str(k)] for k in seeds],0)).max()<1.e-10
            values[m]=event(z,B[m],r)
    for fam in families:values[fam+'_mean']=sum(values[fam+str(seed)] for seed in seeds)/3
    for sub,sel in [('all',p==2),('active',(p==2)&active)]:
        ids=np.unique(g[sel]);n=len(ids)
        boot=np.random.default_rng(4601).integers(n,size=(5000,n))
        rows={}
        errors=[];individual=[];contrasts=[]
        for m,u in values.items():
            rate=np.vstack([u[sel&(g==k)].mean(0) for k in ids])
            rows[m]=rate[:,:7]
            a=rate.mean(0)
            errors.append(np.max(abs(a[:7]-met.loc[(tag,sub,m),list(measures)].to_numpy(float))))
            for j,ch in enumerate('NPT'):
                fields=['absolute_mean','channel_bg','const_reach','const_blocked','ramp_reach','ramp_blocked']
                y=gap.loc[(tag,sub,m,ch),fields].to_numpy(float)
                individual.append(np.max(abs(y-a[[7+j,10+j,13+j,19+j,16+j,22+j]])))
        for m in values:
            if m==pre:continue
            v=rows[pre]-rows[m]
            ci=np.quantile(v[boot].mean(1),[.025,.975],axis=0)
            for j,metric in enumerate(measures):
                x=diff.loc[(tag,sub,m,metric)]
                test=np.array([rows[pre][:,j].mean(),rows[m][:,j].mean(),v[:,j].mean(),*ci[:,j]])
                contrasts.append(np.max(abs(test-x[['candidate','baseline','delta','lo','hi']].to_numpy(float))))
        err=max(errors+individual+contrasts)
        assert err<1e-8,(tag,sub,err)
        print('REVIEW',tag,sub,n,err,flush=True)
        yield [tag,sub,int(sel.sum()),n,len(errors)*7,len(individual)*6,len(contrasts),cal_error,
               max(errors),max(individual),max(contrasts)]
if __name__=='__main__':
    guard=lock('verify')
    setup(True)
    B,e=check_cal()
    report=[row for tag in tags for row in review(tag,B,e)]
    write('audit',report,'clock subset windows groups metrics diagnostic_fields contrasts calibration_error metric_error distance_error pair_error')
