"""Only the original fitting periods. Never mix held-fold and training residuals."""
import sys,os,json,fcntl,time,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import lstsq
from coding import branches,net21,seeds
from operator_d import kernels,checks
sys.path.append('reports/g0c')
from common import archive,design,historian,blocks,validate
from score import fit

out=Path('runs/g0d')
old=Path('runs/g0c')


def save(name,value):
    text=json.dumps(value,allow_nan=False,indent=2,default=lambda n:n.item())
    with (out/(name+'.json')).open('x') as f:f.write(text+'\n')


def qr(H,y,train,model):
    mat=H.cpu().numpy()
    Y=y.cpu().numpy()
    rows,w=train
    sel=rows.cpu().numpy()
    w=w.cpu().numpy()
    mean=np.average(mat[sel],axis=0,weights=w)
    sd=np.sqrt(np.average((mat[sel]-mean)**2,axis=0,weights=w)).clip(1.e-8)
    Z=np.column_stack([np.ones(len(Y)),(mat-mean)/sd])
    reg=np.diag(np.r_[0.,np.full(H.shape[1],np.sqrt(.0053))])
    M=np.vstack([Z[sel]*np.sqrt(w[:,None]),reg])
    y0=np.r_[Y[sel]*np.sqrt(w),np.zeros(len(reg))]
    beta=lstsq(M,y0,lapack_driver='gelsy')[0]
    return float(np.max(abs((Z@beta-model.cpu().numpy())[~sel])))


def regress(H,y,train):
    rows,w=train
    a=H[rows]
    m=w@a
    s=torch.sqrt(w@((a-m)**2)).clamp_min(1e-8)
    a=(a-m)/s
    X=a.T*w
    y0=w@y[rows]
    h=X@a
    h.diagonal().add_(.0053)
    beta=torch.linalg.solve(h,X@(y[rows]-y0))
    return (H-m)/s@beta+y0


def train_card(tag,D,H,q,lin,cross,g,f,Y,A,path,scalar):
    assert not path.exists()
    tic=time.time()
    names=['native','ordered','linear','outside'] if tag==0 else ['native','ordered']
    m=net21(tag)
    seed=[0,42,123,789][tag]
    with np.load(old/f'b{tag}.npz') as cache:
        assert np.array_equal(g,cache['g']) and np.array_equal(f,cache['f']) and seed==int(cache['tag'])
        ref=cache['pred'][0]
    z=torch.empty((len(names),30,len(q),768),dtype=torch.float32,device='cuda')
    replay=0.
    for j in range(0,len(q),128):
        a=slice(j,j+128)
        features,val=branches(m,q[a],lin[a],cross[a],tag==0)
        replay=max(replay,float(abs(val.cpu().numpy()-ref[a]).max()))
        z[:,:,a]=features.transpose(1,2)
    assert replay<.003 and torch.isfinite(z).all()
    # Test zero update, plus all-causal coefficient identity established separately.
    a=slice(0,13)
    zero=torch.zeros_like(lin[a])
    zz=branches(m,q[a],zero,zero,tag==0)[0]
    identity=float((zz-zz[:1]).abs().max())
    assert identity<1.e-7 and float((z[0,:,a]-z[1,:,a]).abs().max())>0
    del m
    print('forward',seed,'aligned',round(time.time()-tic,1),flush=True)
    audit=0.
    allnames=names+(['physical','shared','history'] if tag==0 else [])
    result={n:np.full((len(q),30),np.nan) for n in allnames}
    with np.load(old/'predictions.npz') as cache:base_oof=cache['physical']
    base_gap=0.
    for k in range(4):
        tr=f!=k
        te=~tr
        assert not set(g[te])&set(g[tr])
        _,j,n=np.unique(g[tr],return_inverse=True,return_counts=True)
        train=torch.as_tensor(tr,device='cuda'),torch.as_tensor(1./n[j]/len(n),device='cuda')
        # Recreate the G0c training-side fitted values. Never use another fold's coefficients.
        base=np.stack([fit(A[:,b],Y[:,b],tr,g) for b in range(30)],axis=1)
        base_gap=max(base_gap,float(abs(base[te]-base_oof[te]).max()))
        assert base_gap<1.e-8
        resid=torch.as_tensor(Y-base,dtype=torch.float64,device='cuda')
        if tag==0:result['physical'][te]=base_oof[te]
        for b in range(30):
            common=torch.cat([H,D[:,b],scalar[:,b]],dim=1)
            assert common.shape[1]==55
            models={name:torch.cat([common,z[i,b].double()],dim=1) for i,name in enumerate(names)}
            if tag==0:
                models['shared']=common
                models['history']=torch.cat([common,q],dim=1)
            for name,U in models.items():
                pred=regress(U,resid[:,b],train)
                if k==tag and b==5 and name=='ordered':
                    audit=qr(U,resid[:,b],train,pred)
                    assert audit<1.e-6
                result[name][te,b]=base_oof[te,b]+pred[~train[0]].cpu().numpy()
        print('fold',seed,k,round(time.time()-tic,1),flush=True)
    assert all(np.isfinite(v).all() for v in result.values())
    tmp=Path(os.environ['GASPATH_SCRATCH'])/path.name
    np.savez(tmp,**result,seed=seed,fold=f,g=g)
    os.link(tmp,path)
    save('worker'+str(tag),dict(seed=seed,replay=replay,zero=identity,qr=audit,base_gap=base_gap))
    print('verified',seed,flush=True)


def main(card):
    assert __debug__ and out.resolve()==Path.cwd()/out and seeds==[42,123,789]
    assert torch.cuda.device_count()==1 and card in (0,1)
    guard=(out/f'card{card}.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[0,3] if not card else [1,2]
    todo=[i for i in jobs if not (out/f'pred{i}.npz').exists()]
    if not todo:return
    x,g,f,active,c=archive()
    D=design(x,c)
    Y=blocks(x[:,320:,3]-x[:,312:320,3].mean(1,keepdims=True))
    q,z=historian(x[:,:320])
    b=blocks(q)
    H=np.column_stack([q[:,-16:],b,np.einsum('bi,bij->bj',b,z)])
    tensor=lambda v:torch.as_tensor(v,device='cuda',dtype=torch.float64)
    p=tensor(x[:,:,0])
    lin,cross,s=kernels(p)
    assert not lin.triu(1).any() and not cross.triu(1).any() and torch.isfinite(s).all()
    if not card and not (out/'causal.json').exists():
        proof=checks(p)
        proof.update(validate(x,c))
        # Aggregate coefficient magnitudes, no matched response enters the encoder.
        for name,where in [('all',np.ones(len(g),bool)),('active',active)]:
            w=torch.as_tensor(where,device='cuda')
            proof[name]=dict(linear_rms=float(lin[w].square().sum(-1).mean().sqrt()),
                             cross_rms=float(cross[w].square().sum(-1).mean().sqrt()))
        save('causal',proof)
    for tag in todo:
        train_card(tag,tensor(D),tensor(H),tensor(q),lin,cross,g,f,Y,D,out/f'pred{tag}.npz',s)


if __name__=='__main__': main(int(sys.argv[1]))
