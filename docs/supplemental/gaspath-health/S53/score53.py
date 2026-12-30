"""P is fixed. The first column replaces random R by H, only for the matched seeds.
The second column preserves all original S52 comparisons, including R."""
from common53 import *
from fit46 import pieces
from score48 import estimate,pair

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
            prior=origin.output(name,tag,i)[0]
            cached=y-estimate(a,None,z,v,prior,origin.fit(name)['beta'])
            if name==pre:return np.stack([cached,cached])
            h=name.replace('rand','hybrid')
            new,checks=output(h,tag,i)
            out['forward'].append([tag,h,len(i),*checks])
            return np.stack([y-estimate(a,None,z,v,new,fit(h)['beta']),cached])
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
    ref_table=pd.read_csv(origin.D/'effects.csv',float_precision='round_trip').set_index(
        ['clock','condition','control'],verify_integrity=True)
    for c,mask,b in cases:
        p=stats[pre,c][:,:,3]
        meta=[tag,c,int(mask.sum()),len(p)]
        assert np.array_equal(p[:,0],p[:,1])
        for j,ch in enumerate(('speed','pressure','temp','joint')):
            out['path'].append([*meta,ch,*pair(stats[pre,c][:,0,j],stats['rand_mean',c][:,0,j])])
        diffs=[]
        for name in controls+keys[1:]:
            x=stats[name,c][:,:,3]
            current=pair(p[:,0],x[:,0])
            prior_result=pair(p[:,1],x[:,1])
            prior_row=ref_table.loc[(tag,c,name)]
            cols=['pretrained','baseline','reduction','delta','lo','hi','lower']
            assert int(prior_row.windows)==mask.sum() and int(prior_row.groups)==len(p)
            diffs.append(abs(prior_row[cols].to_numpy(float)-prior_result).max())
            out['effects'].append([*meta,name,*prior_result])
            if name.startswith('rand'):
                h=name.replace('rand','hybrid')
                contrast=pair(*x.T)
                assert np.allclose(p[:,0]-x[:,1],(p[:,0]-x[:,0])+(x[:,0]-x[:,1]),rtol=0,atol=1e-13)
                assert abs(current[3]+contrast[3]-prior_result[3])<1e-12
                out['blocks'].append([*meta,h,*current])
                out['change'].append([*meta,h,*contrast])
            else:assert np.array_equal(x[:,0],x[:,1])
        assert len(diffs)==19 and max(diffs)<1e-8,(c,diffs)
        out['reference'].append([*meta,len(diffs),max(diffs)])
    print('S52 reference OK',tag,flush=True)

def main():
    guard=lock('score')
    frozen()
    a=dataset()
    for k in range(4):training(k,a)
    maps=[];checks=[]
    swaps=[]
    for pos,key in enumerate(hybrids,1):
        set_of_reports=[]
        for stage in ('train','evaluate'):
            for card in ((0,1) if pos==3 else (pos-1,)):
                with np.load(R/f'swap_{stage}_{card}_{pos}.npz') as f:
                    assert str(f['code'])==code()
                    set_of_reports.append(f['report'])
        rep=set_of_reports[0]
        assert all(np.array_equal(x,rep) for x in set_of_reports)
        assert len(rep)==14 and min(rep)>0 and rep[1]>=sum(rep[2:])
        swaps.append([key,len(set_of_reports),*rep])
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
    write('swap',swaps,'model checks preserved block_tensors '+' '.join('layer'+str(k) for k in range(12)))
    write('fit',maps,'model fold windows segments fine_error coarse_error held_or_full')
    write('encoder',checks,'model probes native_error batch_error cross_error native_modules regression_error')
    ids='clock condition windows groups '
    diff='delta lo hi lower'
    fields={'effects':ids+'control pretrained baseline reduction '+diff,
            'blocks':ids+'control pretrained hybrid reduction '+diff,
            'change':ids+'control hybrid random reduction '+diff,
            'path':ids+'channel pretrained hybrid reduction '+diff,
            'reference':ids+'checks max_error',
            'forward':'clock model windows probes native_error batch_error cross_error native_modules prediction_error'}
    out={k:[] for k in fields}
    for tag in tags:evaluate(tag,out)
    for key,cols in fields.items():write(key,out[key],cols)
if __name__=='__main__':main()
