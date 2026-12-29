"""T uses native probabilities. F uses the fit-only mean and recomputes each value vector."""
import time,sys
from common50 import *
import learner47
from encode21 import torch,net21
from base21 import seeds as model_seeds

def apply_time(h,op,A,alt=False):
    m=op.self_attention
    n,l,dim=h.shape
    h0=op.layer_norm(h)
    v=m.v(h0).view(n//3,3,l,m.n_heads,m.kv_proj_dim).transpose(2,3)
    if alt:
        # Rows in A are query positions, columns are key positions.
        msg=torch.einsum("chij,bchjd->bchid",A,v)
    else:msg=torch.matmul(A,v)
    return h+m.o(msg.transpose(2,3).reshape(n,l,m.inner_dim))

def make_predict(m):
    med=list(m.chronos_config.quantiles).index(.5)
    assert med==10 and len(m.encoder.block)==12 and not m.training
    def branch(x,k,mode,A,collect):
        n=len(x)
        if mode=="native":
            ids=torch.arange(n,device=x.device)
            p=m(context=x,group_ids=ids,num_output_patches=k).quantile_preds[:,med]
        else:
            a,_,ls=m._prepare_patched_context(x,None)
            f=m._prepare_patched_future(None,None,ls,k,n)[0]
            reg=m.shared(torch.full((n,1),m.config.reg_token_id,dtype=torch.long,device=x.device))
            h=torch.cat([m.input_patch_embedding(a),reg,m.input_patch_embedding(f)],1)
            _,l,dim=h.shape
            assert l==(51 if k==30 else 11)
            pos=torch.arange(l,device=x.device)[None].float()
            mask=h.new_zeros(1,1,1,l)
            single=h.new_zeros(1,1,1,1)
            for j,layer in enumerate(m.encoder.block):
                op,ga,ff=layer.layer
                if mode in ("record","replay"):
                    res=op(h,position_ids=pos,attention_mask=mask,output_attentions=True)
                    w=res.attn_weights
                    if mode=="record":
                        collect(j,w.reshape(n//3,3,-1,l,l))
                        b=res[0]
                    else:
                        u=op.self_attention
                        v=u.v(op.layer_norm(h)).reshape(n,l,u.n_heads,u.kv_proj_dim).transpose(1,2)
                        b=h+u.o((w@v).transpose(1,2).reshape(n,l,u.inner_dim))
                        assert torch.allclose(b,res[0],atol=1.e-5,rtol=1.e-5)
                else:
                    assert mode in ("fixed","alt")
                    b=apply_time(h,op,A[j],alt=mode=="alt")
                u=ga.layer_norm(b).reshape(n*l,1,dim)
                v=ga.self_attention(u,mask=single)[0]
                h=ff(b+v.reshape_as(b))
            o=m.output_patch_embedding(m.encoder.final_layer_norm(h[:,-k:]))
            pred=o.reshape(n,k,21,16)[:,:,med].reshape(n,-1)
            p=m.instance_norm.inverse(pred,ls)
        return p.repeat_interleave(30//k,dim=1).reshape(-1,3,30,16).mean(-1).transpose(1,2)
    def predict(h,mode,A=(None,None),collect=None):
        x=torch.as_tensor(h,device="cuda").transpose(1,2).reshape(-1,320)
        out=[]
        for a,(z,k) in enumerate(((x,30),(x.reshape(-1,64,5).mean(2),6))):
            out.append(branch(z,k,mode,A[a],lambda j,p:collect(a,j,p)))
        return torch.stack(out).cpu().numpy()
    return predict

def fit_operator(key,fit,g,h,forward,heads):
    path=bank_path(key)
    if path.exists():return check_bank(key,fit,g)
    # No calibration or evaluation arrays enter the estimator.
    assert h.shape==(8719,320,3) and len(g)==len(h)
    groups,cnt=np.unique(g,return_counts=True)
    order=np.argsort(g,kind="stable")
    prob=old.weights(g)
    assert len(groups)==27 and abs(prob.sum()-1.)<1e-12
    assert max(abs(prob[g==s].sum()-1./27) for s in groups)<1e-12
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
                cross[a][j]+=t[spans[0]:spans[-1]+1].sum(0)/(27*int(cnt[np.searchsorted(groups,s)]))
            seen[a,j]+=len(t)
        forward(h[idx],"record",collect=ingest)
    assert (seen==len(h)).all()
    err=max((a-b).abs().max().item() for a,b in zip(accum,cross))
    row=max((a.float().sum(-1)-1).abs().max().item() for a in accum)
    assert err<1e-7 and row<1e-5
    assert all(a.min().item()>=0 for a in accum)
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,source=code_sig(),model=key,fit=fit,groups=g,checks=[len(h),len(groups),heads,err,row],
             fine=accum[0].float().cpu().numpy(),coarse=accum[1].float().cpu().numpy())
    tmp.replace(path)
    print("fit only",key,len(h),len(groups),err,row,flush=True)
    return check_bank(key,fit,g)

def run_clock(tag,key,i,h,A,forward):
    if runfile(tag,key).is_file():
        get(tag,key,i)
        print("verified cache",tag,key,flush=True)
        return
    j=np.unique(np.r_[np.arange(0,len(h),1000),len(h)-1])
    assert len(j)==19 and h.shape==(len(i),320,3)
    T,_=prev.get(tag,key,i)
    native=forward(h[j],"native")
    gap=float(abs(T[:,j]-native).max())
    rep=float(abs(forward(h[j],"replay")-native).max())
    probe=forward(h[j],"fixed",A)
    alt=float(abs(forward(h[j],"alt",A)-probe).max())
    assert max(gap,rep,alt)<.003,(key,tag,gap,rep,alt)
    F=np.empty_like(T)
    for start in range(0,len(h),128):
        F[:,start:start+128]=forward(h[start:start+128],"fixed",A)
        if start%8192==0:print(tag,key,start,len(h),flush=True)
    batch=float(abs(probe-F[:,j]).max())
    assert batch<.003 and np.isfinite(F).all()
    save(tag,key,i,F,[len(j),gap,rep,alt,batch])
    print("OK",tag,key,gap,rep,alt,batch,flush=True)

@torch.inference_mode()
def main(card):
    assert card in (0,1) and list(seeds)==model_seeds
    guard=worker_lock(card)
    ready()
    d=[old.sample(t) for t in tags]
    fit=check_partition(*d)
    g=d[0]["g"][fit]
    x=inputs(d[0],fit)
    test={}
    for tag,a in zip(tags,d):
        i=select(a,tag)
        test[tag]=(i,inputs(a,i))
    del a,d
    for index in (card,card+2):
        key=changed[index]
        model=net21(index)
        forward=make_predict(model)
        heads=model.encoder.block[0].layer[0].self_attention.n_heads
        start=time.monotonic()
        u,v,_=fit_operator(key,fit,g,x,forward,heads)
        bank=tuple(torch.as_tensor(w,device="cuda") for w in (u,v))
        for tag in tags:run_clock(tag,key,*test[tag],bank,forward)
        print("DONE",key,round(time.monotonic()-start,1),flush=True)
        del model,forward,bank
    print("FINISHED",card,flush=True)
if __name__=="__main__":main(int(sys.argv[1]))
