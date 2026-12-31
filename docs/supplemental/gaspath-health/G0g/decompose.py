"""G0g. Reuse locked S54 outputs, verify against S55, then attribute loss changes.
No optimization, threshold, accelerator or raw data export. Run with run.sh.
"""
import os, json, fcntl
from pathlib import Path
import numpy as np
import common55 as old
import common54 as s
from monitor55 import sig
from collections import Counter

D=Path('runs/g0g')
FAMS=('tcn','rand')
SEEDS=(42,123,789)
CH=('speed','pressure','temp','joint')
SCALE=np.array([20.,5.,1.])
T='parallel_pre'
STORED=(T,'tail','tcn_ensemble')
audit=Counter()
def check(label,x,y,tol=1e-8):
    x,y=np.asarray(x),np.asarray(y)
    assert x.shape==y.shape,(label,x.shape,y.shape)
    err=float(np.max(np.abs(x-y)))
    assert err<tol,(label,err)
    audit[label]=max(err,audit[label])
    audit[label+'_n']+=1


def recover(tag):
    """Build only predictions already defined by the fixed S54 coefficients."""
    d=s.old.sample(tag)
    i=s.select(d,tag)
    assert np.array_equal(i,np.flatnonzero(d['p']>=2))
    hi=np.ptp(d['x'][i,312:,0].astype(float),axis=1)>d['cut']
    assert np.array_equal(hi,d['active'][i])
    mask=hi & (d['p'][i]==2)
    g=d['g'][i][mask]
    assert (len(g),len(np.unique(g)))=={'original':(533,30),'other':(504,29)}[tag]
    with np.load(old.R/(tag+'.npz')) as archive:
        assert str(archive['src'])==sig()
        for name,expected in [('i',i),('g',d['g'][i]),('phase',d['p'][i]),('active',hi)]:
            assert np.array_equal(archive[name],expected)
        v=d['driver'][i]
        x=d['x'][i].copy()
        y=x[:,320:,1:].astype(float).reshape(-1,30,16,3).mean(2)-v[:,320:].astype(float).reshape(-1,30,16,3).mean(2)
        x[:,320:,1:]=0
        a,long,z,q,_=s.pieces(dict(x=x,driver=v,c=d['c'][i]))
        h=x[:,:320,1:]-v[:,:320]
        assert np.array_equal(h,s.inputs(d,i)) and not x[:,320:,1:].any()
        aa=dict(a=a,long=long,z=z,v=q,h=h)
        with np.load(s.old.R/'head_tail.npz') as f:
            b=f['beta']
            assert b.shape==(3,30,62)
            baser=y-f[tag][i]
        check('history',baser,y-s.apply(aa,None,'tail',b))
        rr={}; columns={}
        def save(m,r,u):
            check('S55mean',r.mean(1),archive[m])
            if m in STORED:
                check('S55blocks',r,archive['blocks_'+m])
                r=archive['blocks_'+m]
            rr[m]=r[mask]
            columns[m]=u
            check('readout',baser[mask]-rr[m],u.sum(0))

        save('tail',baser,np.zeros((3,)+y[mask].shape))
        for m in (T,)+tuple(f+str(seed) for f in FAMS for seed in SEEDS):
            net=s.fixed_net(tag,i,m)
            beta=s.readfit(m)['beta']
            r=y-s.apply(aa,net,m,beta)
            # Independent audit of d as intercept + old columns and both network columns.
            u=np.empty((3,)+y[mask].shape)
            for j in range(3):
                A,X=s.design(aa,None,j,'tail')
                db=beta[j,:,:62]-b[j]
                assert A.shape[1]==54 and X.shape[2]==7
                u[0,:,:,j]=db[:,0]+A[mask]@db[:,1:55].T+np.einsum('ntk,tk->nt',X[mask],db[:,55:])
                u[1:,:,:,j]=net[:,:,:,j][:,mask]*beta[j,:,62:].T[:,None,:]
            save(m,r,u)
        for f in FAMS:
            keys=[f+str(k) for k in SEEDS]
            name=f+'_ensemble'
            r=sum(rr[k]/3. for k in keys)
            check('ensemble_mean',r.mean(1),archive[name][mask])
            if name in STORED:
                check('ensemble_block',r,archive['blocks_'+name][mask])
                r=archive['blocks_'+name][mask]
            rr[name]=r
            columns[name]=sum(columns[k]/3. for k in keys)
            check('readout',baser[mask]-r,columns[name].sum(0))
    return g,rr,columns


def summarize(g,rr,columns,tag):
    groups,inv,n=np.unique(g,return_inverse=True,return_counts=True)
    def pool(x):
        raw=x.mean(axis=1)
        a=np.stack([raw[g==j].mean(0) for j in groups])
        return np.column_stack((a,(a/SCALE).mean(1)))
    def rate(x):
        a=np.stack([x[g==j].mean((0,1)) for j in groups])
        return np.column_stack((a,a.mean(1)))
    draw=np.random.default_rng(4601).integers(len(n),size=(5000,len(n)))
    data={k:dict(mae=pool(abs(v))) for k,v in rr.items()}
    def average(f):
        items=[data[f+str(k)] for k in SEEDS]
        data[f+'_mean']={key:np.mean([d[key] for d in items],axis=0) for key in items[0]}
    for f in FAMS:average(f)
    def ci(v):
        return [float(v.mean()),*map(float,np.quantile(v[draw].mean(1),[.025,.975]))]
    for tbl in ('effects','path'):
        raw=old.csv(s.D,tbl)
        raw=raw[(raw.clock==tag)&(raw.condition=='active480')]
        for name in data:
            if name==T:continue
            for j in ([3] if tbl=='effects' else range(3)):
                x=data[T]['mae'][:,j];y=data[name]['mae'][:,j]
                rows=raw[raw.control==name]
                if j<3:rows=rows[rows.channel==CH[j]]
                assert len(rows)==1
                row=rows.iloc[0]
                assert row.windows==len(g) and row.groups==len(n)
                check('S54',[x.mean(),y.mean(),1-x.mean()/y.mean(),*ci(x-y),sum(x<y)],
                      [row[k] for k in ('pretrained','baseline','reduction','delta','lo','hi','lower')])
    print('S54 replay',tag,audit['S54'],flush=True)
    return data,pool,rate,ci,(inv,n),draw


def losses(g,rr,columns,state):
    data,pool,rate,ci,(inv,n),draw=state
    e=rr['tail']
    base=data['tail']['mae']
    for name,r in rr.items():
        if name=='tail':continue
        d=e-r
        a=abs(e)-abs(r)
        B=a>0
        R=e*d<0
        O=(a<0)&~R
        Z=a==0
        assert (B.astype(int)+R+O+Z==1).all()
        benefit=pool(a*B)
        reverse=pool(-a*R)
        over=pool(-a*O)
        # Alternative construction by unsigned steps and a two-error boundary.
        right=(np.sign(d)==np.sign(e))&(d!=0)
        check('effective',np.maximum(0,a),np.maximum(0,np.minimum(abs(d),2*abs(e)-abs(d)))*right)
        check('reverse',-a*R,abs(d)*(~right & (e!=0)))
        check('excess',-a*O,np.maximum(0,abs(d)-2*abs(e))*(right|(e==0)))
        check('segments',base-data[name]['mae'],benefit-reverse-over)
        # Independent direct weighting, preserving equal segment weights.
        for u in (a,a*B,-a*R,-a*O,B,R,O,Z):
            w=1./(len(n)*30*n[inv])
            check('direct',np.einsum('n,ntj->j',w,u),pool(u)[:,:3].mean(0))
        linear,fine,slow=columns[name]
        data[name].update(B=benefit,R=reverse,O=over,B_rate=rate(B),R_rate=rate(R),
                       O_rate=rate(O),tie=rate(Z),zero_base_loss=rate((e==0)&O),
                       absolute_step=pool(abs(d)),refitted=pool(abs(linear)),fine=pool(abs(fine)),
                       slow=pool(abs(slow)),network_pair=pool(abs(fine+slow)))
    for f in FAMS:
        ks=[data[f+str(k)] for k in SEEDS]
        data[f+'_mean']={key:np.mean([d[key] for d in ks],axis=0) for key in ks[0]}
    out=dict(windows=len(g),groups=len(n),models={},contrasts={})
    for name,cur in data.items():
        out['models'][name]={ch:{k:ci(val[:,j]) for k,val in cur.items()} for j,ch in enumerate(CH)}
        if name in (T,'tail'):continue
        pairs=out['contrasts'][name]={}
        t=data[T]
        gain=cur['mae']-t['mae']
        useful=t['B']-cur['B']
        rev=cur['R']-t['R']
        excess=cur['O']-t['O']
        check('contrast',gain,useful+rev+excess)
        for j,ch in enumerate(CH):
            c=pairs[ch]={k:ci(v[:,j]) for k,v in [('G',gain),('B',useful),('R',rev),('O',excess),('H',rev-gain/2)]}
            c['reduction']=float(gain[:,j].mean()/cur['mae'][:,j].mean())
            c['wins']=int((gain[:,j]>0).sum())
            if j<3:
                c['contribution']=ci(gain[:,j]/(3*SCALE[j]))
        check('joint',gain[:,3],(gain[:,:3]/SCALE).mean(1))
    result={}
    for f in FAMS:
        def joint(key):return out['contrasts'][f+key]['joint']
        ok=all(joint(str(k))['G'][0]>0 for k in SEEDS)
        rev=all(joint(str(k))['H'][0]>0 for k in SEEDS)
        for kind in ('_mean','_ensemble'):
            u=joint(kind)
            ok=ok and u['G'][1]>0 and u['reduction']>=.03
            rev=rev and u['H'][1]>0
        result[f]=dict(net_advantage=ok,major_reverse=ok and rev)
    out['decision']=result
    return out


def main():
    assert __debug__ and tuple(s.tags)==('original','other') and s.pre==T and tuple(s.seeds)==SEEDS
    assert tuple(old.amp)==tuple(SCALE)
    lock=(D/'check.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=D/'ledger.json'
    assert not path.exists()
    old.setup(True)
    old.check_partition()
    both={}
    for tag in s.tags:
        g,r,c=recover(tag)
        both[tag]=(g,r,c,summarize(g,r,c,tag))
    assert audit['S54_n']==88
    result={tag:losses(*both[tag]) for tag in s.tags}
    result['audit']=dict(audit)
    result['support']=all(row['major_reverse'] for tag in s.tags for row in result[tag]['decision'].values())
    tmp=Path(os.environ['GASPATH_SCRATCH'])/'ledger.json'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    os.link(tmp,path)
    print('Completed',result['audit'],result['support'])


if __name__=='__main__':main()
