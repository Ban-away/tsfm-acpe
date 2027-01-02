"""A single pre-specified auxiliary thermal measurement pair. Run via run.sh from authorized workspace."""
from pathlib import Path
import fcntl,sys,os
import numpy as np
from probe import data,origin,base,encode,s,s51,net21,torch,solve,predict
R=Path("runs/balance01");D=Path("reports/balance01")
def signature():
    return s.old.sig(D/'protocol.md',D/'test.py',D/'sample.py',D/'run.sh',
        R/'sample.npz',Path('runs/anchor01/starts.npz'),Path('reports/intake02/probe.py'),s.R/'frozen.npz')
def sample():
    d,a,q,_=data()
    v=np.load(R/'sample.npz')
    l=np.load('runs/anchor01/starts.npz')
    use=l['p']==0
    assert np.array_equal(l['t'][use],d['t']) and np.array_equal(v['t'],d['t'])
    assert np.array_equal(l['g'][use],d['g']) and np.all(v['use'])
    return d,a,q,v['h'],l['y0'][use],v['ret']
def design(b,o,l):
    h,z=s.design(b,None,2,'tail')
    def pair(w):return np.c_[w[:,1],w[:,1]-w[:,0]]
    # level and change in supply pressure & temperature, unit inertia energy increments.
    feed=o[:,:,:2].mean(2);oilp=o[:,:,5:7].mean(2)
    heat=o[:,:,2:4].mean(2)-feed
    energy=(o[:,1,13:15]-o[:,0,13:15])*(.5*(np.pi/30)**2)
    v=np.c_[h[:,:3],l[:,:2],o[:,1,9]]
    j,k=np.triu_indices(v.shape[1])
    h=np.c_[h,v[:,3:],o[:,1,8],energy,pair(oilp),pair(feed),v[:,j]*v[:,k]]
    assert h.shape[1]==85 and z.shape[2]==7
    return h,z,pair(heat)
def leak(d,b,par,o,l):
    i=slice(None,None,53);h,z,H=design(b,o,l);err=0.
    for j in (0,1,5,12,23,29):
        alt={k:x[i].copy() for k,x in d.items()}
        alt['x'][:,320:,1:]+=23.
        alt['x'][:,320+16*(j+1):,0]-=91.
        l2=l[i].copy();l2[:,2]+=8
        w=o[i].copy();w[:,:,4]-=11
        f=base(alt,*par)
        hh,zz,HH=design(f,w,l2)
        err=max(err,abs(hh-h[i]).max(),abs(HH-H[i]).max(),abs(zz[:,:j+1]-z[i,:j+1]).max(),abs(f['h']-b['h'][i]).max())
    assert err<1.e-7
    return err
def run(card):
    lock=(R/f'gpu{card}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert __debug__ and torch.cuda.device_count()==1 and card in (0,1)
    print(card,torch.cuda.get_device_name(),flush=True)
    d,a,q,o,l,temp=sample()
    sig=signature()
    model=net21(0)
    assert not any(p.requires_grad for p in model.parameters()) and len(model.encoder.block)==12 and list(model.chronos_config.quantiles).index(.5)==10
    for k in (card,card+2):
        target=R/f'out{k}.npz'
        if target.exists():
            assert str(np.load(target)['sig'])==sig
            print('reuse',k);continue
        te,old,_=s51.read_fold(k,s.pre,a)
        tr=d['folds']!=k
        assert np.array_equal(np.flatnonzero(~tr),te)
        par=origin(q,d,k);b=base(d,*par)
        match=abs(b['h'][te]-a['h'][te]).max()
        assert match<1e-6
        gap=leak(d,b,par,o,l)
        h,z,H=design(b,o,l)
        net=np.empty((len(tr),30,2))
        net[te]=old[0,:,:,:,2].transpose(1,2,0)
        sub=te[::37]
        diff=abs(net[sub]-encode(model,b['h'][sub,:,2])).max()
        print('checks',k,tr.sum(),len(te),gap,match,diff,flush=True)
        assert diff<.003
        net[tr]=encode(model,b['h'][tr,:,2])
        assert np.isfinite(net).all()
        out={}
        for key,y,lim in [('oil',temp,1.),('change',b['y'][:,:,2],.15),('level',b['y'][:,:,2]+l[:,2,None],1.)]:
            for fam in (['R'] if key=='oil' else ['R','T']):
                Z=z if fam=='R' else np.concatenate([z,net],2)
                for plus,X in [('',h),('H',np.c_[h,H])]:
                    label=key+fam+plus
                    predicted,co=solve(X,Z,y,d['g'],tr,lim)
                    assert abs(predicted[te]-predict(X[te],Z[te],co)).max()<1e-7
                    out[label]=y[te]-predicted[te]
                    out['beta'+label]=co
        X=np.c_[np.ones(len(tr)),o[:,1,2:4]]
        co=np.linalg.lstsq(X[tr],o[tr,1,4],rcond=None)[0]
        out['rlinear']=o[te,1,4]-X[te]@co
        s.save(target,net=net,te=te,meta=np.array([k,tr.sum(),len(te),gap,match,diff]),sig=sig,**out)
        print('sealed',k,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
