"""One frozen pass through layers 1-8. Fork native, physical and displaced branches."""
import os,sys,fcntl,time
from common import *
sys.path.insert(0,'reports/s21_codex')
from encode21 import net21, torch
from base21 import seeds


def split_ff(ff,b,z):
    if z is None:
        return ff(b)
    # Decompose history along the normalized thermal innovation. Last 31 tokens have no split.
    orig=b[:,:20].double()
    zt=z.transpose(1,2)
    coord=zt@orig
    rest=orig-z@coord
    out=ff(torch.cat([coord.float(),rest.float(),b[:,20:]],1))
    a=out[:,:1].double()
    other=out[:,1:21].double()
    new=other+z@(a-zt@other)
    return torch.cat([new.float(),out[:,21:]],1)


@torch.inference_mode()
def forward(m,q,z,pre,audit=False):
    x=torch.as_tensor(q,device='cuda',dtype=torch.float32)
    n=len(q)
    med=list(m.chronos_config.quantiles).index(.5)
    assert med==10 and len(m.encoder.block)==12 and not m.training
    parts,_,ls=m._prepare_patched_context(x,None)
    future=m._prepare_patched_future(None,None,ls,30,n)[0]
    reg=m.shared(torch.full((n,1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
    h=torch.cat([m.input_patch_embedding(parts),reg,m.input_patch_embedding(future)],1)
    _,l,d=h.shape
    assert l==51 and d==768
    pos=torch.arange(l,device='cuda')[None].float()
    mask=h.new_zeros(1,1,1,l)
    singleton=h.new_zeros(1,1,1,1)
    def stage(prev,i,axis):
        op,ga,ff=m.encoder.block[i].layer
        b=op(prev,position_ids=pos,attention_mask=mask)[0]
        a=ga.layer_norm(b).reshape(n*l,1,d)
        b=b+ga.self_attention(a,mask=singleton)[0].reshape_as(b)
        return split_ff(ff,b,axis)
    for j in range(8):h=stage(h,j,None)
    zt=torch.as_tensor(z,device='cuda',dtype=torch.float64)
    axes=[None,zt[:,:,:1]]
    if pre:axes.append(zt[:,:,1:2])
    if audit:axes.append(torch.zeros_like(zt[:,:,:1]))
    out=[]
    for axis in axes:
        v=h
        for j in range(8,12):
            v=stage(v,j,axis if j<11 else None)
        a=m.output_patch_embedding(m.encoder.final_layer_norm(v[:,-30:]))
        u=a.reshape(n,30,21,16)[:,:,med].reshape(n,-1)
        y=m.instance_norm.inverse(u,ls)
        out.append(y)
    if audit:
        y=m(context=x,group_ids=torch.arange(n,device=x.device),num_output_patches=30).quantile_preds[:,med]
        err=float((y-out[0]).abs().max())
        zero=float((out.pop()-out[0]).abs().max())
        assert max(err,zero)<.003,(err,zero)
    a=torch.stack(out).reshape(len(out),n,30,16).mean(-1).cpu().numpy()
    a=a-q[None,:,-8:].mean(-1)[:,:,None]
    return a,([err,zero] if audit else None)


def main(card):
    assert torch.cuda.device_count()==1 and card in (0,1) and seeds==[42,123,789]
    guard=(out/f'guard{card}').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[0,3] if card==0 else [1,2]
    assert all(not (out/f'b{j}.npz').exists() for j in jobs)
    x,g,f,active,c=archive()
    q,z=historian(x[:,:320])
    if card==0:
        info=validate(x,c)
        info.update(dict(zero_true=int((np.linalg.norm(z[:,:,0],axis=1)==0).sum()),
                         zero_control=int((np.linalg.norm(z[:,:,1],axis=1)==0).sum())))
        safe_save('causal.json',info)
    for j in jobs:
        tag=[0,*seeds][j]
        m=net21(j)
        pos=np.linspace(0,len(q)-1,17,dtype=int)
        check,errs=forward(m,q[pos],z[pos],not j,True)
        copy=x[pos,:320].copy()
        copy[:,:,3]+=2.+.03*copy[:,:,0]
        qa,za=historian(copy)
        err=float(abs(forward(m,qa,za,not j)[0]-check).max())
        assert err<.003
        tic=time.time()
        y=np.empty((3 if j==0 else 2,len(q),30))
        for start in range(0,len(q),128):
            s=slice(start,start+128)
            y[:,s],_=forward(m,q[s],z[s],not j)
            if start%2560==0:print('job',tag,start,round(time.time()-tic,1))
        gap=float(abs(y[:,pos]-check).max())
        assert gap<.003 and np.isfinite(y).all() and np.any(y[0]!=y[1])
        temp=Path(os.environ['GASPATH_SCRATCH'])/f'b{j}.npz'
        np.savez(temp,pred=y,tag=tag,g=g,f=f)
        os.link(temp,out/temp.name)
        safe_save(f'control{j}.json',dict(tag=tag,native=errs[0],flat=errs[1],affine=err,batch=gap))
        del m
        print('complete',j)


if __name__=='__main__':
    assert __debug__ and out.resolve()==Path.cwd()/out
    main(int(sys.argv[1]))
