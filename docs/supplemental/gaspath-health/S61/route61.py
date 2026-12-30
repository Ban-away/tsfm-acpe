"""Paired historical-content interventions on a frozen singleton-group encoder."""
from pathlib import Path
import time,sys,fcntl
import numpy as np
import common54 as s
import learner47
from encode21 import torch as T,net21
D=Path('reports/s61_codex')
R=Path('runs/s61_codex')
keys=s.changed
def signature():
    return s.old.sig(D/'protocol.md',D/'route61.py',s.R/'frozen.npz',s.s49.D/'group49.py',Path('reports/s21_codex/encode21.py'))
def path(tag,key):return R/(tag+'_'+key+'.npz')
def get(tag,key,ix):
    with np.load(path(tag,key)) as z:
        assert str(z['sig'])==signature() and np.array_equal(ix,z['ix'])
        assert z['pred'].shape==(3,2,len(ix),30,3) and np.isfinite(z['pred']).all()
        return z['pred'],z['check']
def branch(m,x,k,test):
    a,_,ls=m._prepare_patched_context(x,None)
    n,p,d=a.shape
    assert (p,k) in ((20,30),(4,6)) and d==48 and a[:,:,32:].eq(1).all()
    f=m._prepare_patched_future(None,None,ls,k,n)[0]
    emb=m.input_patch_embedding
    l=p+1+k
    mask=a.new_zeros(1,1,1,l)
    single=a.new_zeros(1,1,1,1)
    pos=T.arange(l,device='cuda')[None].float()
    idx=T.arange(p,device='cuda').reshape(4,-1)[[2,1,0,3]].flatten()
    assert T.equal(idx[idx],T.arange(p,device='cuda'))
    alt=a.clone();alt[:,:,16:32]=a[:,idx,16:32]
    recent=a.clone();recent[:,-p//4:,16:32]=a[:,-p//4:,16:32].flip((1,2))
    assert T.equal(alt[:,-p//4:],a[:,-p//4:]) and T.equal(recent[:,:3*p//4],a[:,:3*p//4])
    for t in [recent,alt]:
        assert T.equal(t[:,:,:16],a[:,:,:16]) and T.equal(t[:,:,32:],a[:,:,32:])
    reg=m.shared(T.full((n,1),m.config.reg_token_id,dtype=T.long,device='cuda'))
    other=T.cat((reg,emb(f)),1)
    e=emb(a);ea=emb(alt);er=emb(recent)
    h=T.cat((e,other),1)
    hp=T.cat((ea,other),1)
    shift=T.stack((ea-e,er-e))
    if test:
        shift=T.cat((shift,shift[:1]*0))
        placebo=T.cat((e[:,idx],other),1)
        moved=pos.clone();moved[:,:p]=pos[:,idx]
    arms=len(shift)
    state=h[:,p+1:].unsqueeze(0).expand(arms,-1,-1,-1)
    def post(z):
        q=ga.layer_norm(z).reshape(-1,1,768)
        return ff(z+ga.self_attention(q,mask=single)[0].reshape_as(z))
    for block in m.encoder.block:
        op,ga,ff=block.layer
        res=op(h,position_ids=pos,attention_mask=mask,output_attentions=True)
        w=res.attn_weights[:,:,-k:,:]
        u=op.self_attention
        # Native history and register on every layer. Shadows cannot write into them.
        source=T.cat((h[None,:,:p]+shift,h[None,:,p:p+1].expand(arms,-1,-1,-1),state),dim=2)
        v=u.v(op.layer_norm(source)).reshape(arms,n,l,u.n_heads,u.kv_proj_dim).transpose(2,3)
        msg=(w[None]@v).transpose(2,3).reshape(arms,n,k,u.inner_dim)
        state=post(state+u.o(msg))
        h=post(res[0])
        hp=post(op(hp,position_ids=pos,attention_mask=mask)[0])
        if test:placebo=post(op(placebo,position_ids=moved,attention_mask=mask)[0])
    def decode(z):
        y=m.output_patch_embedding(m.encoder.final_layer_norm(z[:,-k:])).reshape(n,k,21,16)[:,:,10].reshape(n,-1)
        y=m.instance_norm.inverse(y,ls)
        return y.repeat_interleave(30//k,dim=1).reshape(-1,3,30,16).mean(-1).transpose(1,2)
    original=decode(h)
    checks=[0.,0.]
    if test:checks=[float((decode(z)-original).abs().max()) for z in (placebo,state[2])]
    return T.stack((original,decode(hp),decode(state[0]),decode(state[1]))).cpu().numpy(),checks
@T.inference_mode()
def main(card):
    assert __debug__ and card in (0,1) and T.cuda.device_count()==1
    lk=(R/f'gpu{card}.lock').open('a')
    fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    s.frozen();tag=s.tags[card]
    assert keys==(s.pre,'rand42','rand123','rand789')
    d=s.old.sample(tag);ix=s.select(d,tag);h=s.inputs(d,ix)
    assert np.array_equal(h,d['x'][ix,:320,1:]-d['driver'][ix,:320])
    assert not set(d['g'][ix])&set(s.fitted_data()['g'])
    del d
    print(tag,len(ix),T.cuda.get_device_name(0))
    for number,key in enumerate(keys):
        out=path(tag,key)
        if out.exists():get(tag,key,ix);continue
        m=net21(number)
        assert not m.training and len(m.encoder.block)==12 and list(m.chronos_config.quantiles).index(.5)==10
        base=s.fixed_net(tag,ix,key)
        y=np.empty((3,*base.shape),np.float32)
        tic=time.monotonic();err=np.zeros((2,3))
        for i in range(0,len(ix),128):
            sl=slice(i,i+128)
            x=T.as_tensor(h[sl],device='cuda').transpose(1,2).reshape(-1,320)
            probe=i%4096==0 or i+128>=len(ix)
            for j,(u,k) in enumerate([(x,30),(x.reshape(-1,64,5).mean(2),6)]):
                z,c=branch(m,u,k,probe)
                err[j]=np.maximum(err[j],[abs(z[0]-base[j,sl]).max(),*c])
                assert err.max()<.003 and np.isfinite(z).all(),(key,i,err)
                y[:,j,sl]=z[1:]
            if probe:print(key,i,round(time.monotonic()-tic,1),err.max())
        tmp=out.with_suffix('.part.npz')
        np.savez(tmp,pred=y,ix=ix,sig=signature(),check=err)
        tmp.replace(out)
        print('complete',tag,key,err.tolist())
        del m,y
if __name__=='__main__':main(int(sys.argv[1]))
