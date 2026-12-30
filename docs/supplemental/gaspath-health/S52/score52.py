"""Use fixed heads and archived S47 controls. Old network estimates are for attribution only."""
from common52 import *
from fit46 import pieces
from score48 import estimate,pair,delta_ci

def evaluate(tag,out):
    d=old.sample(tag)
    i=select(d,tag)
    g=d['g'][i]
    late=d['p'][i]==2
    net=d['x'][i,792:,0].mean(1)
    cases=[('first96',late,6),('active480',late&d['active'][i],30),
           ('all480',late,30),('up480',late&(net>=60),30),('down480',late&(net<=-60),30),
           ('short480',~late,30)]
    a,_,z,v,y=[x[i] for x in pieces(d)]
    for arr in (a,z,v):arr.setflags(write=False)
    base=np.load(old.R/('base_'+tag+'.npz'))
    assert abs(y-base['driver'][i]).max()<1e-8
    stats={}
    def arm(name):
        if name in changed:
            values,checks=output(name,tag,i)
            # No archived estimates enter the linear probe or its regression.
            current=estimate(a,None,z,v,values,fit(name)['beta'])
            before=estimate(a,None,z,v,ref.prev.get(tag,name,i)[0],prior.coefs(name)[0][0])
            out['forward'].append([tag,name,len(i),*checks])
            return np.stack([y-current,y-before])
        if name in base.files:r=base[name][i]
        else:
            with np.load(old.R/('head_'+name+'.npz')) as f:r=y-f[tag][i]
        return np.stack([r,r])
    def capture(name,r):
        assert np.isfinite(r).all()
        for c,mask,b in cases:
            point=(np.abs(r[:,mask,:b])/old.amp).mean(2)
            s=old.by(point.transpose(1,0,2),g[mask])
            stats[name,c]=np.concatenate([s,s.mean(2,keepdims=True)],2)
    for name in (pre,'common','history','last','tail'):capture(name,arm(name))
    for family in families:
        total=0.
        for s in seeds:
            name=family+str(s)
            r=arm(name)
            total=total+r/3.
            capture(name,r)
        capture(family+'_ensemble',total)
        for c,*_ in cases:stats[family+'_mean',c]=np.mean([stats[family+str(s),c] for s in seeds],axis=0)
    base.close()
    ref_table=pd.read_csv(prior.D/'dynamic.csv',float_precision='round_trip').set_index(
        ['clock','condition','control'],verify_integrity=True)
    for c,mask,b in cases:
        p=stats[pre,c][:,:,3]
        meta=[tag,c,int(mask.sum()),len(p)]
        out['change'].append([*meta,pre,*pair(*p.T)])
        for j,ch in enumerate(('speed','pressure','temp','joint')):
            out['path'].append([*meta,ch,*pair(*stats[pre,c][:,:,j].T)])
        diffs=[]
        for name in controls+keys[1:]:
            x=stats[name,c][:,:,3]
            current=pair(p[:,0],x[:,0])
            prior_result=pair(p[:,1],x[:,1])
            prior_row=ref_table.loc[(tag,c,name)]
            cols=['pretrained','baseline','reduction','delta','lo','hi','lower']
            assert int(prior_row.windows)==mask.sum() and int(prior_row.groups)==len(p)
            diffs.append(abs(prior_row[cols].to_numpy(float)-prior_result).max())
            out['effects'].append([*meta,name,*current])
            if name.startswith('rand'):
                out['change'].append([*meta,name,*pair(*x.T)])
                # New pretrained-minus-random minus the same contrast with the original head.
                after=p[:,0]-x[:,0]
                before=p[:,1]-x[:,1]
                out['interaction'].append([*meta,name,after.mean(),before.mean(),*delta_ci(after,before)])
            else:assert np.array_equal(x[:,0],x[:,1])
        assert len(diffs)==19 and max(diffs)<1e-8,(c,diffs)
        out['reference'].append([*meta,len(diffs),max(diffs)])
    print('S51 reference OK',tag,flush=True)

def main():
    guard=lock('score')
    frozen()
    a=dataset()
    for k in range(4):training(k,a)
    maps=[];checks=[]
    for key in changed:
        params=fit(key)
        checks.append([key,*params['audit'],float(params['replay'])])
        for k,row in enumerate(params['checks']):
            with np.load(R/f'head_{key}_{k}.npz') as w:
                assert str(w['code'])==code() and str(w['model'])==key and int(w['fold'])==k
                assert w['fine'].shape==(768,3) and w['coarse'].shape==(768,7)
                assert w['fine_y'].shape==(1,) and w['coarse_y'].shape==(5,)
                assert np.array_equal(row,w['checks']) and max(row[2:])<1e-7
                if k==4:
                    assert (w['seen']==1).all()
                    assert all(np.array_equal(w[col],params[col]) for col in ('fine','fine_y','coarse','coarse_y'))
                maps.append([key,k,*row,int((a['fold']==k).sum()) if k<4 else len(a['fit'])])
    write('fit',maps,'model fold windows segments fine_error coarse_error held_or_full')
    write('encoder',checks,'model probes native_error batch_error cross_error native_modules regression_error')
    ids='clock condition windows groups '
    diff='delta lo hi lower'
    fields={'effects':ids+'control pretrained baseline reduction '+diff,
            'change':ids+'method linear native reduction '+diff,
            'interaction':ids+'control linear_gap native_gap '+diff,
            'path':ids+'channel linear native reduction '+diff,
            'reference':ids+'checks max_error',
            'forward':'clock model windows probes native_error batch_error cross_error native_modules prediction_error'}
    out={k:[] for k in fields}
    for tag in tags:evaluate(tag,out)
    for key,cols in fields.items():write(key,out[key],cols)
if __name__=='__main__':main()
