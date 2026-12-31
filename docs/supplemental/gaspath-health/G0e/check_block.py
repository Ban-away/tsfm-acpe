"""Verify the transport identity on deterministic synthetic inputs only."""
import os,sys,fcntl,json
from pathlib import Path
import numpy as np
import torch
from tangent import fixtures,synthetic,coefficient,scan,split
sys.path.insert(0,'reports/s21_codex')
from encode21 import net21
from base21 import seeds

out=Path('runs/g0e')


def check(tag):
    m=net21(tag)
    assert len(m.encoder.block)==12 and not m.training
    assert not any(p.requires_grad for p in m.parameters())
    assert abs(float(m.chronos_config.quantiles[10])-.5)<1.e-7
    p=fixtures()
    K=coefficient(p)
    n=len(p)
    t=np.arange(320)
    hist=.7*np.cos(t/21.)+.2*np.sin(t/5.)+.03*np.sin(t/2.)
    x=torch.tensor(np.repeat(hist[None,:],n,0),device='cuda',dtype=torch.float32)
    pos=torch.arange(51,device=x.device)[None].float()
    mask=x.new_zeros(1,1,1,51)
    single=x.new_zeros(1,1,1,1)
    def rest(b,ga,ff):
        u=ga.layer_norm(b).reshape(-1,1,768)
        return ff(b+ga.self_attention(u,mask=single)[0].reshape_as(b))
    with torch.no_grad():
        expected=m(context=x,group_ids=torch.arange(n,device=x.device),num_output_patches=30).quantile_preds[:,10].reshape(n,30,16).mean(2)
        patches,_,ls=m._prepare_patched_context(x,None)
        empty=m._prepare_patched_future(None,None,ls,30,n)[0]
        token=m.shared(torch.full((n,1),m.config.reg_token_id,dtype=torch.long,device=x.device))
        h=torch.cat([m.input_patch_embedding(patches),token,m.input_patch_embedding(empty)],1)
        assert h.shape==(n,51,768)
        for i,block in enumerate(m.encoder.block):
            op,ga,ff=block.layer
            b=op(h,position_ids=pos,attention_mask=mask)[0]
            if i<11:h=rest(b,ga,ff)
        e=(b-h)[:,-30:].double().cpu().numpy()
        u=b[:,-30:].detach().clone()
    # Single-variable group attention and the remainder are pointwise across query positions.
    u.requires_grad_(True)
    value=m.encoder.final_layer_norm(rest(u,ga,ff))
    y=m.output_patch_embedding(value).reshape(n,30,21,16)[:,:,10].reshape(n,480)
    actual=m.instance_norm.inverse(y,ls).reshape(n,30,16).mean(2)
    replay=float((actual.detach()-expected).abs().max())
    assert replay<.003
    one=torch.autograd.grad(actual[0,10],u,retain_graph=True)[0].detach()
    assert one[0,10].abs().max()>0
    one[0,10]=0
    assert not one.any()
    J=torch.autograd.grad(actual.sum(),u)[0].double().cpu().numpy()
    v=scan(p,e)[...,1].reshape(n,30,16,-1).mean(2)
    I,O,T=split(K,J,e)
    diagonal=K*np.eye(30)
    flat=np.repeat(J[:,:1],30,axis=1)
    A,B,_=split(K,flat,e)
    C,D,_=split(diagonal,J,e)
    checks=dict(same_gradient=abs(A-B).max(),diagonal=abs(C-D).max(),
                decomposition=abs(I-O-T).max(),first=abs(I[:,0]-O[:,0]).max(),
                explicit=abs(v-K@e).max(),zero=abs(I[6]).max(),
                mirror=abs(I[:6:2]-I[1:6:2]).max())
    assert max(checks.values())<1e-9,checks
    # Magnitudes only diagnose arithmetic, never used to rank networks.
    return dict(seed=[0,*seeds][tag],replay=replay,errors=checks,
                cross_abs_max=float(np.max(abs(T))),
                synthetic_nonzero=bool(np.max(abs(T))>1e-9))


def main(card):
    assert __debug__ and out.resolve()==Path.cwd()/out and card in (0,1)
    assert seeds==[42,123,789] and torch.cuda.device_count()==1
    guard=(out/f'block{card}.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    name=f'synthetic{card}.json'
    assert not (out/name).exists()
    stats={'math':synthetic() if not card else {},'checks':[]}
    for j in ([0,3] if card==0 else [1,2]):
        stats['checks'].append(check(j))
        print('checked',j,flush=True)
    tmp=Path(os.environ['GASPATH_SCRATCH'])/name
    tmp.write_text(json.dumps(stats,allow_nan=False,indent=2,default=lambda z:z.item())+'\n')
    os.link(tmp,out/name)


if __name__=='__main__':main(int(sys.argv[1]))
