"""Compare old and matching heads on identical frozen late outputs. Never update weights here."""
from common51 import *
from fit46 import pieces
from score48 import estimate,coefficient,pair,delta_ci

def frozen():
    ready()
    assert str(np.load(R/'frozen.npz')['code'])==old.sig(*(R/('beta_'+m+'.npz') for m in changed))
    for m in changed:coefs(m)

def prior(file,index):
    return pd.read_csv(prev.D/(file+'.csv'),float_precision='round_trip').set_index(
        ['clock','condition',*index.split()],verify_integrity=True)
def evaluate(tag,tables):
    d=old.sample(tag)
    i=select(d,tag)
    g=d['g'][i]
    late=d['p'][i]==2
    net=d['x'][i,792:,0].mean(1)
    cases=[('first96',late,6),('active480',late&d['active'][i],30),('all480',late,30),
           ('up480',late&(net>=60),30),('down480',late&(net<=-60),30),('short480',~late,30)]
    a,_,z,v,y=[x[i] for x in pieces(d)]
    for arr in (a,z,v):arr.setflags(write=False)
    base=np.load(old.R/('base_'+tag+'.npz'))
    assert abs(y-base['driver'][i]).max()<1e-8
    stats={}
    def arm(name):
        if name in base.files:orig=base[name][i]
        else:
            with np.load(old.R/('head_'+name+'.npz')) as h:orig=y-h[tag][i]
        if name not in changed:return np.broadcast_to(orig,(2,2,*orig.shape))
        # Each array is (readout, operator, windows, blocks, channels). Row 0 is the frozen S50 reference.
        T=prev.prev.get(tag,name,i)[0]
        F=prev.get(tag,name,i)[0]
        q=coefficient(name)
        b=coefs(name)[0]
        pred=np.stack([[estimate(a,None,z,v,features,q if head==0 else b[op])
                     for op,features in enumerate((T,F))] for head in range(2)])
        assert np.isfinite(pred).all()
        return y-pred
    def capture(key,r):
        for c,mask,stop in cases:
            point=(np.abs(r[:,:,mask,:stop])/old.amp).mean(3)
            e=old.by(point.transpose(2,0,1,3),g[mask])
            stats[key,c]=np.concatenate([e,e.mean(3,keepdims=True)],3)
    for name in (pre,'common','history','last','tail'):capture(name,arm(name))
    for family in families:
        total=0.
        for s in seeds:
            k=family+str(s)
            x=arm(k)
            capture(k,x)
            total=total+x/3.
        capture(family+'_ensemble',total)
        for c,*_ in cases:
            stats[family+'_mean',c]=np.mean([stats[family+str(s),c] for s in seeds],axis=0)
    base.close()
    ref={k:prior(k,'control') for k in ('dynamic','fixed','interaction')}
    ref['time']=prior('time','method')
    ref['path']=prior('path','path channel')
    for c,mask,b in cases:
        P=stats[pre,c]
        joint=P[:,:,:,3]
        meta=[tag,c,int(mask.sum()),len(P)]
        diffs=[]
        def check(name,labels,vals):
            row=ref[name].loc[(tag,c,*labels)]
            assert int(row.windows)==int(mask.sum()) and int(row.groups)==len(P)
            cols={'dynamic':['pretrained','baseline'],'fixed':['pretrained','baseline'],
                'time':['T','F'],'path':['T','F'],'interaction':[]}[name]
            q=cols+(['reduction'] if cols else [])+['delta','lo','hi']
            diffs.append(max(abs(row[q].to_numpy(float)-np.asarray(vals[:-1]))))
            if int(row.lower)!=vals[-1]:
                # A difference that is numerically tied is not used to claim segment wins.
                assert name=='time' and labels[0]!=pre and abs(row.delta)<1e-10
        check('time',[pre],pair(*joint[:,0].T))
        tables['time'].append([*meta,pre,*pair(*joint[:,1].T)])
        for key in controls+keys[1:]:
            S=stats[key,c][:,:,:,3]
            for j,side in enumerate(('dynamic','fixed')):
                check(side,[key],pair(joint[:,0,j],S[:,0,j]))
                tables[side].append([*meta,key,*pair(joint[:,1,j],S[:,1,j])])
            if key.startswith('rand'):
                check('time',[key],pair(*S[:,0].T))
                check('interaction',[key],delta_ci(joint[:,0,0]-joint[:,0,1],S[:,0,0]-S[:,0,1]))
                tables['time'].append([*meta,key,*pair(*S[:,1].T)])
                tables['interaction'].append([*meta,key,*delta_ci(joint[:,1,0]-joint[:,1,1],S[:,1,0]-S[:,1,1])])
            else:assert np.array_equal(S[:,0],S[:,1]) and np.array_equal(S[:,:,0],S[:,:,1])
        for j,ch in enumerate(('speed','pressure','temp','joint')):
            orig=P[:,0,:,j];new=P[:,1,:,j]
            check('path',['readout',ch],pair(*orig.T))
            tables['path'].append([*meta,ch,*pair(*new.T)])
            for side,t in enumerate(('dynamic','fixed')):
                tables['adapt'].append([*meta,ch,t,*pair(new[:,side],orig[:,side])])
            newdiff=new[:,0]-new[:,1]
            olddiff=orig[:,0]-orig[:,1]
            tables['gap'].append([*meta,ch,newdiff.mean(),olddiff.mean(),*delta_ci(newdiff,olddiff)])
        assert len(diffs)==53 and max(diffs)<1e-8,(tag,c,len(diffs),max(diffs))
        tables['reference'].append([*meta,len(diffs),max(diffs)])
    print('S50 replay OK',tag,flush=True)

def main():
    lock1=lock('scorer')
    frozen()
    ids='clock condition windows groups '
    delta='delta lo hi lower'
    vs=ids+'control pretrained baseline reduction '+delta
    cols={'time':ids+'method T F reduction '+delta,'interaction':ids+'control '+delta,
          'path':ids+'channel T F reduction '+delta,'dynamic':vs,'fixed':vs,
          'adapt':ids+'channel method matched inherited reduction '+delta,
          'gap':ids+'channel matched_gap inherited_gap '+delta,'reference':ids+'checks max_error'}
    tables={k:[] for k in cols}
    for tag in tags:evaluate(tag,tables)
    for k in cols:write(k,tables[k],cols[k])
if __name__=='__main__':main()
