"""Paired segment uncertainty for predeclared two-timescale temperature monitoring."""
from pathlib import Path
import numpy as np
import pandas as pd
import fcntl,sys
D=Path('reports/s34_codex'); R=Path('runs/s34_codex')
prev=Path('reports/s33_codex')
sys.path.insert(0,str(prev))
import slow33

def write(name,rows,labels):
    assert name.startswith('accum')
    out=pd.DataFrame(rows,columns=labels.split())
    assert len(out) and out.notna().all().all() and np.isfinite(out.select_dtypes('number')).all().all()
    q=D/(name+'.tmp')
    out.to_csv(q,index=False,float_format='%.10f')
    q.replace(D/(name+'.csv'))

def check_existing(name,rows,labels):
    assert name=='slow_bg'
    a=pd.read_csv(prev/(name+'.csv'))
    b=pd.DataFrame(rows,columns=labels.split())
    pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1.e-8,rtol=0.)

def auc_weights(group,rng):
    _,index,counts=np.unique(group,return_inverse=True,return_counts=True)
    size=len(counts)
    freq=np.vstack([np.ones(size),rng.multinomial(size,np.full(size,1/size),size=5000)])
    return freq[:,index]/size/counts[index]

def dist(z):
    return [z[0],*np.quantile(z[1:],[.025,.975])]

def signal(level,local,original=False,groups=None):
    def ewma(q,tau):
        alpha=np.exp(-65/(60*tau))
        y=q.copy()
        for i in range(1,len(q)):
            if original and groups[i]!=groups[i-1]:continue
            y[i]=alpha*y[i-1]+(1-alpha)*q[i]
        return y
    u=ewma(level,12);v=ewma(local,4)
    return dict(level=level,matched=local,blend=.5*(level+local),level12=u,local4=v,dual=.5*(u+v))

def gain(model,x,indices,at,start):
    # Time zero belongs to the replay only. The detector never sees this variable.
    def profile(ii):
        minute=x['minute'][ii]-x['minute'][start].reshape((len(start),)+(1,)*(ii.ndim-1))
        return np.clip((minute[...,None]+np.arange(64)+.5)/1440.,0.,1.).mean(-1)
    win,lag,w,_=model
    delta=profile(indices[:,:,None]-np.arange(win)).mean(-1)
    if lag:
        old=profile(indices[:,:,None]-lag-np.arange(10))
        delta-=(old*w[at]).sum(2)
    assert abs(delta[:,0]).max()<1.e-9
    return delta

def windows(x,G,g,a,p,j,models,ng,t0,L):
    start=np.concatenate([t0[k]+np.arange(32,ng[k]-L+1,L) for k in G if p[t0[k]]!=0])
    ix=start[:,None]+np.arange(-1,L)
    at=np.searchsorted(j,ix)
    assert (j[at]==ix).all() and (g[ix]==g[start,None]).all() and np.all(a[start]>=32)
    assert (np.diff(x['minute'][ix])==65).all() and (np.diff(start)>=L).all()
    te=p[start]==2
    z=[gain(models[k],x,ix[te],at[te],start[te]) for k in ('level','matched')]
    inc={k:y.T for k,y in signal(*[q.T for q in z]).items()}
    return start,at,inc

def calibration(bg,W):
    order=np.argsort(bg)
    cuts=bg[order][np.argmax(W[:,order].cumsum(1)>=.90-1.e-12,axis=1)]
    values,index=np.unique(cuts,return_inverse=True)
    def apply(v,weights):
        return (weights*v[index]).sum(1)
    return cuts,values,apply

def budget(bg,W):
    # Interpolate along the empirical curve only. Strictly exceeding c is a hit.
    # Average two rules with neighbouring attainable background probabilities.
    values=np.unique(bg)
    assert min(values)>0
    values=np.r_[0.,values]
    flags=(bg[None,:]>values[:,None])
    allbg=W@flags.T
    i=(allbg>.1+1.e-12).sum(1)
    row=np.arange(len(i))
    # A sampled group may be absent. Interpolate between adjacent supported cutoffs.
    upper=allbg[row,i]
    lower=allbg[row,i-1]
    assert np.all(upper<=.1+1.e-12) and np.all(lower>.1)
    frac=(.1-upper)/(lower-upper)
    assert min(frac)>=-1.e-9 and max(frac)<=1.+1.e-9
    def apply(v,weights):
        # lower cut = previously supported value, not a held-out zero-weight cutoff
        p=np.maximum.accumulate(np.where(np.diff(allbg,axis=1)<-1.e-12,np.arange(1,len(values)),0),axis=1)
        low=p[row,i-2]
        low[i==1]=0
        assert np.allclose(lower,allbg[row,low])
        return (1-frac)*(weights*v[i]).sum(1)+frac*(weights*v[low]).sum(1)
    assert np.max(abs(apply(flags,W)-.1))<1.e-9
    return values,apply

def first_hits(traces,bg,cuts,amp,impact):
    quiet=bg[None,:]<=cuts[:,None]
    success=[];wrong=[];early=[]
    for sgn in [-1,1]:
        pert=traces+sgn*amp*impact
        q=sgn*slow33.sign(np.stack([pert[:,:-1],pert[:,1:]],2))
        first=(abs(q)>cuts[:,None,None]).argmax(2)
        accepted=q[np.arange(q.shape[0]),first]
        valid=quiet&(accepted>cuts[:,None])
        success.append(valid.astype(float))
        early.append(valid&(65*first+64<=1440))
        wrong.append(quiet&(accepted<-cuts[:,None]))
    return dict(background=~quiet, response=np.mean(success,0), wrong=np.mean(wrong,0),
                both=success[0]*success[1],by24=np.mean(early,0))

def main():
    guard=(R/'accum.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    slow33.write=check_existing
    x,G,g,a,p,j,models,Q,use,threshold,ng,t0=slow33.prepare()
    series=signal(models['level'][3],models['matched'][3],True,g[j])
    hold=[];summary=[];contrast=[];check=[];runs=[]
    start,at,inc=windows(x,G,g,a,p,j,models,ng,t0,34)
    te=p[start]==2
    rng=np.random.default_rng(202634)
    C=auc_weights(g[start[~te]],rng);P=auc_weights(g[start[te]],rng)
    assert (sum(te),sum(~te))==(205,85)
    assert len(set(g[start[te]]))==25 and len(set(g[start[~te]]))==12
    source=pd.read_csv(prev/'slow_replay.csv')
    cache={}
    for k,item in series.items():
        sequences=item[at]
        bg=abs(slow33.sign(np.stack([sequences[:,:-1],sequences[:,1:]],2))).max(1)
        z=bg[te];c=bg[~te]
        cuts,cal_values,cal_map=calibration(c,C)
        values,post_map=budget(z,P)
        calbg=(C*(c[None,:]>cuts[:,None])).sum(1)
        runs.append([k,*dist(cuts),*dist(calbg)])
        for rule,grid,agg in [('calibrated',cal_values,cal_map),('descriptive10',values,post_map)]:
            for amp in [.5,1.]:
                scored=first_hits(sequences[te],z,grid,amp,inc[k])
                vec={m:agg(v,P) for m,v in scored.items()}
                assert np.all(vec['response']+vec['wrong']<=1.-vec['background']+1.e-10)
                if rule=='calibrated' and k in ('level','matched'):
                    oracle=source.query("method==@k and amp==@amp and rule=='episode' and ramp_h==24")
                    err=max(abs(v[0]-oracle[m].item()) for m,v in vec.items())
                    assert err<1.e-8
                    check.append([k,amp,err])
                cache[k,rule,amp]=vec
                for m,v in vec.items():
                    summary.append([k,rule,amp,m,*dist(v)])
                    if k not in ('level','matched'):
                        for base in ('level','matched'):
                            contrast.append([k,base,rule,amp,m,*dist(v-cache[base,rule,amp][m])])
    for L in (34,112):
        start,at,inc=windows(x,G,g,a,p,j,models,ng,t0,L)
        te=p[start]==2;gp=g[start[te]]
        for k,q in inc.items():
            ratio=slow33.wt(gp)@q
            hold.append([k,L,len(gp),len(set(gp)),ratio[24],ratio[34],ratio[-1]])
    write('accum_cut',runs,'method threshold low high cal_background cal_low cal_high')
    write('accum_summary',summary,'method rule amp metric point low high')
    write('accum_contrast',contrast,'method control rule amp metric point low high')
    write('accum_hold',hold,'method length starts groups full_first after34 final')
    write('accum_check',check,'method amp error')
    print('ok')
if __name__=='__main__':main()
