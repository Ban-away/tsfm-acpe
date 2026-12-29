"""Generate only training-fold features for T and F. Never re-encode late windows."""
import sys,time
from common51 import *
from time50 import make_predict,torch,net21,model_seeds

def build(g,h,forward,heads):
    assert h.shape==(len(g),320,3)
    groups,cnt=np.unique(g,return_counts=True)
    order=np.argsort(g,kind="stable")
    prob=old.weights(g)
    assert len(groups) in (20,21) and abs(prob.sum()-1.)<1e-12
    assert max(abs(prob[g==s].sum()-1./len(groups)) for s in groups)<1e-12
    accum=[torch.zeros(12,3,heads,l,l,device="cuda",dtype=torch.float64) for l in (51,11)]
    cross=[torch.zeros_like(a) for a in accum]
    seen=np.zeros((2,12),dtype=int)
    for start in range(0,len(h),96):
        idx=order[start:start+96]
        w=torch.as_tensor(prob[idx],device="cuda").view(-1,1,1,1,1)
        def ingest(a,j,p):
            t=p.double()
            accum[a][j]+=(w*t).sum(0)
            for s in np.unique(g[idx]):
                spans=np.flatnonzero(g[idx]==s)
                assert len(spans)==1+spans[-1]-spans[0]
                cross[a][j]+=t[spans[0]:spans[-1]+1].sum(0)/(len(groups)*int(cnt[np.searchsorted(groups,s)]))
            seen[a,j]+=len(t)
        forward(h[idx],"record",collect=ingest)
    assert (seen==len(h)).all()
    err=max((a-b).abs().max().item() for a,b in zip(accum,cross))
    row=max((a.float().sum(-1)-1).abs().max().item() for a in accum)
    assert err<1e-7 and row<1e-5
    assert all(a.min().item()>=0 for a in accum)
    return tuple(a.float() for a in accum),err,row

def work(k,key,a,forward,heads):
    path=foldpath(k,key)
    if path.exists():
        read_fold(k,key,a)
        print('verified cache',key,k,flush=True)
        return
    tr,te,x=fold(k,a)
    g=a['g']
    valid=a['h'][te]
    assert x.dtype==valid.dtype==np.float32
    bank,err,row=build(g[tr],x,forward,heads)
    assert all(b.shape[:3]==(12,3,12) for b in bank)
    j=np.unique(np.linspace(0,len(te)-1,19,dtype=int))
    nt=forward(valid[j],'native')
    rp=forward(valid[j],'replay')
    fx=forward(valid[j],'fixed',bank)
    alt=forward(valid[j],'alt',bank)
    gap=abs(nt-rp).max()
    fixed=abs(fx-alt).max()
    assert max(gap,fixed)<.003
    out=np.empty((2,2,len(te),30,3),dtype=np.float32)
    for start in range(0,len(te),128):
        h=valid[start:start+128]
        out[0,:,start:start+len(h)]=forward(h,'native')
        out[1,:,start:start+len(h)]=forward(h,'fixed',bank)
    batch=max(abs(out[0][:,j]-nt).max(),abs(out[1][:,j]-fx).max())
    assert batch<.003 and np.isfinite(out).all()
    assert np.any(out[0]!=out[1])
    save(path,source=gpu_sig(),key=key,fold=k,test=te,outputs=out,
         data=old.sig(R/'design.npz',R/f'inputs{k}.npz'),
         fine=bank[0].cpu().numpy(),coarse=bank[1].cpu().numpy(),
         checks=[len(tr),len(te),len(np.unique(g[tr])),len(np.unique(g[te])),heads,len(j),err,row,gap,fixed,batch])
    print('fold complete',key,k,len(tr),len(te),gap,fixed,batch,flush=True)

@torch.inference_mode()
def main(card):
    assert card in (0,1) and list(seeds)==model_seeds and torch.cuda.device_count()==1
    lk=lock(f'worker{card}')
    ready()
    assert str(np.load(R/'complete.npz')['source'])==prep_sig()
    a=fit_data()
    for pos in (card,card+2):
        key=changed[pos]
        start=time.monotonic()
        if all(foldpath(k,key).exists() for k in range(4)):
            for k in range(4):read_fold(k,key,a)
            print('verified all folds',key,flush=True)
            continue
        model=net21(pos)
        forward=make_predict(model)
        heads=model.encoder.block[0].layer[0].self_attention.n_heads
        for k in range(4):
            work(k,key,a,forward,heads)
        print('DONE',key,round(time.monotonic()-start,1),flush=True)
        del model,forward
    print('FINISHED',card,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
