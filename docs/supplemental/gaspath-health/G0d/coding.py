"""Singleton Chronos-2 with a causal, signed state between final time and group attention."""
import sys,torch
sys.path.insert(0,'reports/s21_codex')
from encode21 import net21
from base21 import seeds


@torch.inference_mode()
def branches(m,q,linear,cross,pre):
    n=len(q)
    x=q.float()
    patch,_,ls=m._prepare_patched_context(x,None)
    future=m._prepare_patched_future(None,None,ls,30,n)[0]
    reg=m.shared(torch.full((n,1),m.config.reg_token_id,dtype=torch.long,device=x.device))
    h=torch.cat([m.input_patch_embedding(patch),reg,m.input_patch_embedding(future)],1)
    assert h.shape==(n,51,768) and len(m.encoder.block)==12 and not m.training
    pos=torch.arange(51,device=x.device)[None].float()
    mask=h.new_zeros(1,1,1,51)
    single=h.new_zeros(1,1,1,1)
    def rest(b):
        a=ga.layer_norm(b).reshape(-1,1,768)
        return ff(b+ga.self_attention(a,mask=single)[0].reshape_as(b))
    for j,block in enumerate(m.encoder.block):
        op,ga,ff=block.layer
        b=op(h,position_ids=pos,attention_mask=mask)[0]
        if j<11:
            h=rest(b)
    # The 30 query states above were produced with all future covariates absent.
    message=(b-h)[:,-30:]
    cur=b[:,-30:]
    ordered=(linear+cross).float()@message
    native=rest(cur)
    outputs=[native,rest(cur+ordered)]
    if pre:outputs.extend([rest(cur+linear.float()@message),native+ordered])
    features=m.encoder.final_layer_norm(torch.stack(outputs))
    # Only to compare with previous frozen predictions, never used in new regressions.
    raw=m.output_patch_embedding(features[0]).reshape(n,30,21,16)[:,:,10].reshape(n,480)
    old=m.instance_norm.inverse(raw,ls).reshape(n,30,16).mean(2).double()-q[:,-8:].mean(1,keepdim=True)
    return features,old
