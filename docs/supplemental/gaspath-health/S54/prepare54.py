"""Only fitting rows, metadata, and prior frozen proofs are admitted to fitting."""
from common54 import *
from heads47 import design as legacy

def main():
    guard=lock('prepare')
    installed()
    if (R/'prepared.npz').exists():
        ready(True)
        print('PREPARED cached')
        return
    s52.ready()
    assert str(np.load(s51.R/'complete.npz')['source'])==s51.prep_sig()
    assert str(np.load(s52.R/'prepared.npz')['data'])==old.sig(old.O/'episodes.npz',old.O/'offset.npz')
    audit=pd.read_csv(s52.D/'partition.csv')
    assert len(audit)==4 and audit.overlap.max()==audit.map_overlap.max()==0
    assert audit.filter(regex='error$').max().max()<.001
    d=old.sample('original')
    with np.load(old.O/'offset.npz') as f:b={k:f[k] for k in ('t','p','g')}
    i=s51.prev.check_partition(d,b)
    assert len(i)==8719 and np.array_equal(i,np.flatnonzero(d['p']==0))
    g,p,t=d['g'],d['p'],d['t']
    cal=set(g[p==1]);late=set(g[p>=2])|set(b['g'])
    gap=int(np.diff(np.sort(np.r_[t,b['t']])).min())-800
    with np.load('runs/s36_codex/bench.npz') as f:src=np.unique(f['g'][f['p']==0])
    assert len(src)==28 and len(cal)==17 and len(late)==41 and gap>=0
    assert set(g[i])<=set(src) and not set(src)&(cal|late) and not cal&late
    train={k:d[k][i] for k in ('x','driver','c')}
    data=s51.fit_data()
    assert np.array_equal(i,data['fit'])
    assert np.array_equal(g[i],data['g']) and np.array_equal(d['folds'][i],data['fold'])
    a,h,z,v,y=pieces(train)
    for name,x in zip(('a','z','v','y'),(a,z,v,y)):assert np.array_equal(data[name],x)
    assert np.array_equal(inputs(d,i),data['h'])
    data['long']=h
    assert h.shape==(8719,80)
    for j in range(3):
        new=design(data,None,j,'tail')
        same=legacy((train,a,h,z,v,y),None,j,'tail')
        assert all(np.array_equal(x,q) for x,q in zip(new,same))
    target=apply(data,None,'tail',old_beta('tail'))
    with np.load(old.R/'head_tail.npz') as base:diff=abs(target-base['original'][i]).max()
    assert diff<1e-7
    seen=np.zeros(len(i),int)
    rows=[]
    split=data['fold']
    for k in range(5):
        tr=np.flatnonzero(split!=k)
        te=np.flatnonzero(split==k)
        s=set(src)-set(src[k::4]) if k<4 else set(src)
        held=set(data['g'][te]);included=set(data['g'][tr])
        assert included<=s and not held&s and not s&(cal|late)
        if k<4:
            with np.load(old.R/f'fold{k}.npz') as f:
                assert np.array_equal(i[tr],f['train']) and np.array_equal(i[te],f['test'])
                assert len(tr)==len(f['history'])==len(f['target'])
            u,vv,_=s51.fold(k,data)
            assert np.array_equal(u,tr) and np.array_equal(te,vv)
            assert len(s)==audit.map_groups.iloc[k] and len(te)==audit.target_windows.iloc[k]
            seen[te]+=1
        rows.append([k,len(s),len(tr),len(te),len(included),len(held),len(cal),len(late),
                     len(s&held),len(s&cal),len(s&late),len(cal&late),gap,diff])
    assert (seen==1).all()
    write('isolation',rows,'fold map_groups fit_windows held_windows fit_groups held_groups cal_groups late_groups map_held map_cal map_late cal_late gap_seconds tail_replay')
    save(R/'prepared.npz',signature=signature(),source=inputs_signature(),long=h,tail=data['h'][:,-16:])
    print('PREPARED',len(i),len(src),len(cal),len(late),gap,'tail replay',diff,flush=True)
if __name__=='__main__':main()
