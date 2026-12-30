"""Segment-paired contrasts of native forecasts and counterfactual deliveries."""
from route61 import *
import pandas as pd
import score48
from functools import lru_cache
score48.weights_for=lru_cache(None)(score48.weights_for)
def intervals(u,draw):
    x=np.mean(u[draw],axis=1)
    ci=np.percentile(x,[2.5,97.5,1.25,98.75])
    assert abs(np.array(score48.delta_ci(u,np.zeros_like(u))[1:3])-ci[:2]).max()<1e-8
    return [float(u.mean()),*ci,int((u>0).sum())]
def evaluate(tag,rows,qa,reader=get,modes=('P','E','R')):
    d=s.old.sample(tag);ix=s.select(d,tag)
    a=s.eval_data(d,ix);g=a['g']
    long=d['p'][ix]==2
    pw=d['x'][ix,792:,0].mean(1)
    cases=[('first96',long,6),('active480',long&d['active'][ix],30),('all480',long,30),
           ('up480',long&(pw>=60),30),('down480',long&(pw<=-60),30),('short480',~long,30)]
    refs=pd.read_csv(s.D/'effects.csv').set_index(['clock','condition','control'])
    out={}
    def collect(key,u):
        for case,m,nb in cases:
            vals=abs(u[:,m,:nb]).mean(2).transpose(1,0,2)
            v=s.old.by(vals,g[m])
            out[key,case]=np.concatenate((v,(v/s.old.amp).mean(2,keepdims=True)),2)
    avg=0.
    for key in keys:
        tests,err=reader(tag,key,ix)
        assert err.max()<.003
        for branch,check in enumerate(err):qa.append([tag,key,branch,len(ix),*check])
        net=s.fixed_net(tag,ix,key)
        beta=s.readfit(key)['beta']
        z=np.stack([a['y']-s.apply(a,u,key,beta) for u in (net,*tests)])
        collect(key,z)
        if key!=s.pre:avg=avg+z/3
    collect('rand_ensemble',avg)
    for case,m,_ in cases:
        out['rand_mean',case]=np.mean([out[key,case] for key in keys[1:]],axis=0)
        t=out[s.pre,case]
        n=len(t);draw=np.random.default_rng(4601).integers(n,size=(5000,n))
        for k in [*keys[1:],'rand_mean','rand_ensemble']:
            r=out[k,case]
            z=refs.loc[tag,case,k]
            assert int(z.windows)==m.sum() and z.groups==n
            prior=score48.pair(t[:,0,3],r[:,0,3])
            assert abs(np.array(prior)-z[['pretrained','baseline','reduction','delta','lo','hi','lower']].values).max()<1e-8
            for j,ch in enumerate(s.channels):
                for i,mode in enumerate(modes,1):
                    x,y=t[:,0,j],t[:,i,j]
                    u,v=r[:,0,j],r[:,i,j]
                    rows.append([tag,case,m.sum(),n,mode,ch,k,x.mean(),y.mean(),1-x.mean()/y.mean(),
                                *intervals(y-x,draw),u.mean(),v.mean(),(v-u).mean(),*intervals((y-x)-(v-u),draw)])
if __name__=='__main__':
    assert __debug__
    s.frozen(True)
    rows=[];qa=[]
    for tag in s.tags:evaluate(tag,rows,qa)
    assert len(rows)==720 and len(qa)==16
    for name,data,fields in [('checks',qa,'clock model branch windows native placebo identity'),
         ('effects',rows,'clock condition windows groups mode channel control base changed reduction cost lo hi wide_lo wide_hi worse random_base random_changed random_cost interaction int_lo int_hi int_wide_lo int_wide_hi int_positive')]:
        df=pd.DataFrame(data,columns=fields.split())
        assert not df.isna().any().any() and np.isfinite(df.select_dtypes('number')).all().all()
        tmp=D/(name+'.tmp')
        df.to_csv(tmp,index=False,float_format='%.16g')
        tmp.replace(D/(name+'.csv'))
