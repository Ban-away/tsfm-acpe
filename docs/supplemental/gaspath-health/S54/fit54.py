"""Fit one identical robust readout per model. No backbone training."""
from common54 import *
from fit46 import solve
from score48 import estimate
import learner47 as lite
torch=lite.torch

def probe(key,k,h,y):
    ck=torch.load(old.R/f'{key}_fold{k}.pt',map_location='cpu',weights_only=True)
    assert ck['source']==old.sig(old.D/'learner47.py',old.D/'protocol.md')
    kind=lite.TCN if key.startswith('tcn') else lite.GRU
    net=lite.Two(kind).cuda().eval()
    net.load_state_dict(ck['state'],strict=True)
    assert h.shape==(13,320,3) and y.shape==(2,13,30,3)
    err=abs(lite.predict(net,h)-y).max()
    assert err<.003,(key,k,err)
    return err

def oof(key,a):
    if key in extra:return None,np.empty((0,4))
    n=len(a['fit'])
    if key in changed:
        net=np.empty((2,n,30,3),np.float32)
    else:
        with np.load(old.R/(key+'.npz')) as f:net=f['original'][:,a['fit']]
        rec=pd.read_csv(old.D/(key+'.csv')).set_index('fold',verify_integrity=True)
        assert len(rec)==5 and set(rec.seed)=={int(key[3:])}
    rows=[];uses=np.zeros(n,int)
    for k in range(4):
        held=np.flatnonzero(a['fold']==k)
        if key in changed:
            ix,out,checks=s51.read_fold(k,key,a)
            assert np.array_equal(ix,held) and max(checks[8:])<.003
            assert checks[0]+len(held)==n and checks[1]==len(held)
            net[:,ix]=out[0]  # T only; no fitted template from the alternative F model.
            count=int(checks[5]);err=max(checks[8],checks[10])
        else:
            row=rec.loc[k]
            assert row.train_windows==n-len(held) and row.predict_windows==len(held)
            assert row.predict_groups==len(set(a['g'][held])) and row.train_groups+row.predict_groups==27
            j=held[sample13(len(held))]
            count=len(j);err=probe(key,k,a['h'][j],net[:,j])
        rows.append([k,len(held),count,err])
        uses[held]+=1
    assert np.all(uses==1) and np.isfinite(net).all()
    if key not in changed:
        replay=estimate(a['a'],None,a['z'],a['v'],net,old_beta(key))
        with np.load(old.R/('head_'+key+'.npz')) as f:
            assert np.max(abs(replay-f['original'][a['fit']]))<1e-7
    return net,np.array(rows)

def worker(card):
    guard=lock('gpu'+str(card))
    ready()
    assert card in (0,1) and torch.cuda.device_count()==1
    print('CARD',card,torch.cuda.get_device_name(0),flush=True)
    if sys.argv[1]=='probe':
        frozen()
        rows=[]
        for tag in tags:
            d=old.sample(tag)
            i=select(d,tag)
            j=sample13(len(i))
            h=inputs(d,i[j])
            for key in keys[4+card::2]:
                y=fixed_net(tag,i,key)[:,j]
                rows.append([tag,key,len(j),probe(key,4,h,y)])
            del d
        write('late'+str(card),rows,'clock model samples error')
        return
    a=fitted_data()
    n=len(a['fit'])
    assert n==8719
    mask=np.ones(n,bool)
    for key in jobs[card::2]:
        if fitfile(key).exists():
            readfit(key)
            print('cached',key,flush=True)
            continue
        net,rows=oof(key,a)
        beta=[];err=0.
        for j,limit in enumerate((3.,1.,.15)):
            A,X=design(a,net,j,key)
            if key in keys:
                H,Q=design(a,None,j,'tail')
                assert np.array_equal(H,A) and np.array_equal(X[:,:,:7],Q)
            y,q=solve(A,X,a['y'][:,:,j],a['g'],mask,limit)
            assert np.isfinite(y).all()
            err=max(err,np.max(abs(predict(A,X,q)-y)))
            beta.append(q)
        assert err<1.e-7
        save(fitfile(key),key=key,beta=np.stack(beta),source=stamp(),error=err,card=card,rows=rows)
        print('FIT',card,key,q.shape[-1]-1,err,flush=True)
    torch.cuda.synchronize()
    print('FINISHED',card,torch.cuda.max_memory_allocated(),flush=True)

def seal():
    ready(True)
    report=[];rows=[]
    for j,key in enumerate(jobs):
        f=readfit(key)
        assert int(f['card'])==j%2
        assert len(f['rows'])==(0 if key in extra else 4)
        for r in f['rows']:rows.append([key,*r])
        report.append([key,j%2,8719,27,16,f['beta'].shape[-1]-1,float(f['error'])])
    write('fit',report,'model device windows segments tail columns error')
    write('oof',rows,'model fold windows probes error')
    p=R/'frozen.npz'
    if not p.exists():save(p,seal=seal_hash())
    frozen()
    print('ALL_FROZEN',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:
        assert sys.argv[1] in ('train','probe')
        worker(int(sys.argv[2]))
