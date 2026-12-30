"""Ancillary intervention on three interior fine patches. Reuse the coarse branch."""
import route61 as root
from route61 import s,T,net21,keys,np,D,R,sys,time,fcntl
def path(tag,key):return R/('middle_'+tag+'_'+key+'.npz')
def stamp():
    return s.old.sig(D/'endpoint.md',D/'middle61.py',D/'route61.py',D/'protocol.md',s.R/'frozen.npz')
def get(tag,key,ix):
    with np.load(path(tag,key)) as a:
        assert str(a['sig'])==stamp() and np.array_equal(ix,a['ix'])
        assert a['pred'].shape==(len(ix),30,3) and np.isfinite(a['pred']).all()
        z=s.fixed_net(tag,ix,key).copy()
        z[0]=a['pred']
        return z[None],a['check'][None]
def execute(m,u,probe):
    x=T.as_tensor(u,device='cuda').transpose(1,2).reshape(-1,320)
    n=len(x)
    a,_,ls=m._prepare_patched_context(x,None)
    f=m._prepare_patched_future(None,None,ls,30,n)[0]
    other=m.shared(T.full((n,1),m.config.reg_token_id,dtype=T.long,device='cuda'))
    emb=m.input_patch_embedding
    e=emb(a)
    h=T.cat((e,other,emb(f)),1)
    middle=a[:,16:19].clone()
    middle[:,:,16:32]=a[:,16:19,16:32].flip((1,2))
    assert T.equal(middle[:,:,:16],a[:,16:19,:16])
    assert T.equal(middle[:,:,16:32].reshape(n,48),a[:,:,16:32].reshape(n,320)[:,256:304].flip(1))
    change=emb(middle)-e[:,16:19]
    pos=T.arange(51,device='cuda')[None].float()
    mask=h.new_zeros(1,1,1,51)
    single=h.new_zeros(1,1,1,1)
    state=h[:,21:]
    def finish(z):
        msg=ga.self_attention(ga.layer_norm(z).reshape(-1,1,768),mask=single)[0]
        return ff(z+msg.reshape_as(z))
    for block in m.encoder.block:
        op,ga,ff=block.layer
        raw=op(h,position_ids=pos,attention_mask=mask,output_attentions=True)
        route=raw.attn_weights[:,:,-30:,:]
        u=op.self_attention
        def send(values,target):
            v=u.v(op.layer_norm(values)).view(n,51,u.n_heads,u.kv_proj_dim).transpose(1,2)
            return target+u.o((route@v).transpose(1,2).reshape(n,30,u.inner_dim))
        values=T.cat((h[:,:21],state),1)
        values[:,16:19]+=change
        assert T.equal(values[:,:16],h[:,:16]) and T.equal(values[:,19:21],h[:,19:21])
        state=finish(send(values,state))
        if probe:
            assert T.allclose(send(h,h[:,21:]),raw[0][:,21:],rtol=1.e-5,atol=1.e-5)
        h=finish(raw[0])
    def decode(z):
        y=m.output_patch_embedding(m.encoder.final_layer_norm(z)).view(n,30,21,16)[:,:,10]
        return m.instance_norm.inverse(y.reshape(n,480),ls).reshape(-1,3,30,16).mean(-1).transpose(1,2)
    return T.stack([decode(h[:,21:]),decode(state)]).cpu().numpy()
@T.inference_mode()
def main(card):
    assert __debug__ and card in (0,1) and T.cuda.device_count()==1
    lk=(R/f'gpu{card}.lock').open('a')
    fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    s.frozen();tag=s.tags[card]
    d=s.old.sample(tag);ix=s.select(d,tag);hist=s.inputs(d,ix)
    del d
    for j,key in enumerate(keys):
        p=path(tag,key)
        if p.exists():get(tag,key,ix);continue
        m=net21(j)
        base=s.fixed_net(tag,ix,key)[0]
        y=np.empty_like(base)
        start=time.monotonic();err=0.
        for i in range(0,len(ix),128):
            sl=slice(i,i+128)
            probe=i%4096==0 or i+128>=len(ix)
            ref,y[sl]=execute(m,hist[sl],probe)
            err=max(err,float(abs(ref-base[sl]).max()))
            assert err<.003 and np.isfinite(y[sl]).all()
            if probe:print(key,i,round(time.monotonic()-start,2),err)
        tmp=p.with_suffix('.part.npz')
        np.savez(tmp,sig=stamp(),ix=ix,pred=y,check=[err])
        tmp.replace(p)
        del m
if __name__=='__main__':main(int(sys.argv[1]))
