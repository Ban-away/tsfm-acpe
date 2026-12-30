"""Frozen original T versus T with the same terminal history supplied to all networks."""
from common54 import *
from functools import lru_cache
import score48
from score48 import estimate,pair,delta_ci
# The original seed restarts at 4601 for every length, so matrices for a given n are identical.
score48.weights_for=lru_cache(None)(score48.weights_for)

def evaluate(tag,out,prior):
    d=old.sample(tag)
    ix=select(d,tag)
    a=eval_data(d,ix)
    y,g=a['y'],a['g']
    long=d['p'][ix]==2
    power=d['x'][ix,792:,0].mean(1)
    cases=[('first96',long,6),('active480',long&d['active'][ix],30),
           ('all480',long,30),('up480',long&(power>=60),30),
           ('down480',long&(power<=-60),30),('short480',~long,30)]
    base=np.load(old.R/('base_'+tag+'.npz'))
    assert abs(y-base['driver'][ix]).max()<1e-8
    measured={}
    check=[]
    def arm(key):
        if key in keys:
            net=fixed_net(tag,ix,key)
            x=apply(a,net,key,readfit(key)['beta'])
            before=estimate(a['a'],None,a['z'],a['v'],net,old_beta(key))
            if key not in changed:
                with np.load(old.R/('head_'+key+'.npz')) as f:
                    check.append(abs(before-f[tag][ix]).max())
            return np.stack([y-x,y-before])
        if key in extra:
            r=y-apply(a,None,key,readfit(key)['beta'])
        elif key in base.files:r=base[key][ix]
        else:
            with np.load(old.R/('head_'+key+'.npz')) as f:r=y-f[tag][ix]
            if key=='tail':
                check.append(abs(r-(y-apply(a,None,key,old_beta(key)))).max())
        return np.broadcast_to(r,(2,*r.shape))

    def collect(key,r):
        assert np.isfinite(r).all()
        for c,mask,stop in cases:
            physical=np.abs(r[:,mask,:stop]).mean(2)
            s=old.by(physical.transpose(1,0,2),g[mask])
            measured[key,c]=np.concatenate([s,(s/old.amp).mean(2,keepdims=True)],2)
    for key in (pre,)+linear+extra:collect(key,arm(key))
    for f in families:
        avg=0.
        for seed in seeds:
            k=f+str(seed)
            r=arm(k)
            collect(k,r)
            avg=avg+r/3.
        collect(f+'_ensemble',avg)
        for c,*_ in cases:measured[f+'_mean',c]=np.mean([measured[f+str(s),c] for s in seeds],axis=0)
    base.close()
    assert len(check)==7 and max(check)<1.e-7

    for c,mask,b in cases:
        p=measured[pre,c]
        meta=[tag,c,int(mask.sum()),len(p)]
        diffs=[]
        for key in controls+keys[1:]+extra:
            a0=measured[key,c]
            out['effects'].append([*meta,key,*pair(p[:,0,3],a0[:,0,3])])
            for j,ch in enumerate(channels[:3]):
                out['path'].append([*meta,key,ch,*pair(p[:,0,j],a0[:,0,j])])
            if key not in extra:
                prev=pair(p[:,1,3],a0[:,1,3])
                row=prior.loc[(tag,c,key)]
                assert int(row.windows)==mask.sum() and int(row.groups)==len(p)
                cols=['pretrained','baseline','reduction','delta','lo','hi','lower']
                diffs.append(abs(row[cols].to_numpy(float)-prev).max())
        assert len(diffs)==19 and max(diffs)<1e-8,(c,diffs)
        out['reference'].append([*meta,len(diffs),max(diffs),max(check)])
        for key in keys+summary:
            x=measured[key,c]
            for j in (3,2):
                out['change'].append([*meta,key,channels[j],*pair(*x[:,:,j].T)])
                if key==pre:continue
                now,before=(p[:,:,j]-x[:,:,j]).T
                out['gap'].append([*meta,key,channels[j],now.mean(),before.mean(),*delta_ci(now,before)])
    print('S51 REPLAY',tag,'OK',flush=True)

def main():
    guard=lock('score')
    frozen(True)
    checks=pd.concat([pd.read_csv(D/f'late{j}.csv') for j in (0,1)],ignore_index=True)
    assert len(checks)==12 and checks.error.max()<.003 and (checks.samples==13).all()
    assert set(zip(checks.clock,checks.model))=={(t,m) for t in tags for m in keys[4:]}
    ids='clock condition windows groups '
    fields={'effects':ids+'control pretrained baseline reduction delta lo hi lower',
            'path':ids+'control channel pretrained baseline reduction delta lo hi lower',
            'change':ids+'model channel with_tail without_tail reduction delta lo hi lower',
            'gap':ids+'control channel new_gap old_gap delta lo hi lower',
            'reference':ids+'checks max_error replay_error'}
    prior=pd.read_csv(s51.D/'dynamic.csv',float_precision='round_trip').set_index(
        ['clock','condition','control'],verify_integrity=True)
    out={k:[] for k in fields}
    for tag in tags:evaluate(tag,out,prior)
    for key,cols in fields.items():write(key,out[key],cols)
    print('SCORED',sum(len(x) for k,x in out.items() if k!='reference'),flush=True)

if __name__=='__main__':main()
