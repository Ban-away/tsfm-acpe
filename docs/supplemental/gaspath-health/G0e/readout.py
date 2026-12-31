"""Matched frozen native heads. Reuse all full-dimensional OOF paths; no backbone call."""
from pathlib import Path
import os,sys,fcntl,json
import numpy as np
from scipy.linalg import lstsq
sys.path.extend(['reports/g0c','reports/g0d'])
from common import archive,design,historian,blocks,validate
from score import fit
from operator_d import kernels
import torch

out=Path('runs/g0e')
old=Path('runs/g0d')
root=Path('runs/g0c')
seeds=(0,42,123,789)


def read(p):
    return json.loads(p.read_text())


def save(name,obj):
    p=Path(os.environ['GASPATH_SCRATCH'])/name
    p.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda z:z.item())+'\n')
    os.link(p,out/name)


def inputs():
    x,g,f,active,c=archive()
    Y=blocks(x[:,320:,3]-x[:,312:320,3].mean(1,keepdims=True))
    nets={}
    for i,s in enumerate(seeds):
        suffix=str(s) if s else ''
        with np.load(old/f'pred{i}.npz',allow_pickle=False) as v:
            assert int(v['seed'])==s and np.array_equal(g,v['g']) and np.array_equal(f,v['fold'])
            for nm in (['native','ordered'] if s else ['native','ordered','shared','physical','history','linear','outside']):
                t=v[nm]
                assert t.shape==Y.shape and np.isfinite(t).all()
                nets[nm+suffix]=t
    return x,g,f,active,c,Y,nets


def check_qr(X,y,tr,g,pred):
    _,j,n=np.unique(g[tr],return_inverse=True,return_counts=True)
    w=1/n[j]/len(n)
    mu=np.average(X[tr],weights=w,axis=0)
    sd=np.sqrt(np.average((X[tr]-mu)**2,weights=w,axis=0)).clip(1e-8)
    D=np.column_stack([np.ones(len(g)),(X-mu)/sd])
    L=np.diag(np.r_[0.,np.full(X.shape[1],np.sqrt(.0053))])
    A=np.vstack([D[tr]*np.sqrt(w[:,None]),L])
    target=np.r_[y[tr]*np.sqrt(w),np.zeros(len(L))]
    beta=lstsq(A,target,lapack_driver='gelsy')[0]
    return abs(D[~tr]@beta-pred[~tr]).max()


def run():
    assert __debug__ and out.resolve()==Path.cwd()/out
    lock=(out/'readout.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (out/'heads.npz').exists() and not (out/'audit.json').exists()
    x,g,f,active,c,Y,nets=inputs()
    q,z=historian(x[:,:320])
    b=blocks(q)
    h=np.column_stack([q[:,-16:],b,np.einsum('bi,bij->bj',b,z)])
    D=design(x,c)
    s=kernels(torch.from_numpy(x[:,:,0]))[2].numpy()
    proof=validate(x,c)
    proof.update(qr=0.,base=0.,shared=0.,replay=0.,prefix=0.)
    # Verify temporal cut-off for the five scalar state summaries.
    px=torch.from_numpy(x[::521,:,0])
    for k in range(1,31):
        changed=px.clone()
        changed[:,320+k*16:]+=7000.
        proof['prefix']=max(proof['prefix'],np.max(abs(kernels(changed)[2].numpy()[:,:k]-s[::521,:k])))
    assert proof['prefix']==0
    head={}
    for i,seed in enumerate(seeds):
        a=read(old/f'worker{i}.json')
        assert a['seed']==seed and a['replay']<.003
        proof['replay']=max(proof['replay'],a['replay'])
        with np.load(root/f'b{i}.npz') as val:
            assert np.array_equal(g,val['g']) and np.array_equal(f,val['f']) and int(val['tag'])==seed
            head['head'+(str(seed) if i else '')]=val['pred'][0]
    result={key:np.full_like(Y,np.nan) for key in head}
    cover=np.zeros(len(g),int)
    for k in range(4):
        te=f==k
        tr=~te
        assert not set(g[te])&set(g[tr])
        cover[te]+=1
        for j in range(30):
            base=fit(D[:,j],Y[:,j],tr,g)
            proof['base']=max(proof['base'],abs(base[te]-nets['physical'][te,j]).max())
            res=Y[:,j]-base
            common=np.column_stack([h,D[:,j],s[:,j]])
            assert common.shape==(len(g),55)
            sh=base+fit(common,res,tr,g)
            proof['shared']=max(proof['shared'],abs(sh[te]-nets['shared'][te,j]).max())
            assert proof['shared']<1e-8 and proof['base']<1e-8
            for name,yhat in head.items():
                X=np.column_stack([common,yhat[:,j]])
                pred=fit(X,res,tr,g)
                if j in [5,29]:
                    proof['qr']=max(proof['qr'],check_qr(X,res,tr,g,pred))
                result[name][te,j]=base[te]+pred[te]
        print('verified fold',k,flush=True)
    assert proof['qr']<1e-8 and (cover==1).all() and all(np.isfinite(v).all() for v in result.values())
    tmp=Path(os.environ['GASPATH_SCRATCH'])/'heads.npz'
    np.savez(tmp,**result,g=g,fold=f)
    os.link(tmp,out/tmp.name)
    save('audit.json',proof)
    print(proof,flush=True)


if __name__=='__main__':run()
