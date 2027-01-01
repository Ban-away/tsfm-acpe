"""S63. Frozen singleton Chronos-2, matched staggered tilings, first-block update only."""
from pathlib import Path
import time,sys
import numpy as np
import common54 as s
import learner47
from encode21 import torch,net21
from base21 import seeds
R=Path('runs/s63_codex')
D=Path('reports/s63_codex')
def proof():
    assert __debug__ and s.old.sig(D/'protocol.md')=='2d5c9f018037ec68c75eb22773fd0814f7407c679c487d3beca65bb8269229bb'
    return s.old.sig(D/'protocol.md',D/'forward.py',s.R/'frozen.npz')
def geom():
    eye=torch.eye(20,device='cuda',dtype=torch.float64)
    m=(eye[:-1]+eye[1:])/2
    k=torch.linalg.solve(eye+m.T@m,m.T)
    affine=torch.stack([eye.sum(1),torch.arange(20,device='cuda').double()],1)
    half=affine[:-1].clone();half[:,1]+=.5
    assert (m@affine-half).abs().max()<1.e-12
    assert ((eye+m.T@m)@k-m.T).abs().max()<1.e-12
    return m.float(),k.float()

def block(layer,h,pos):
    op,ga,ff=layer.layer
    n,l,d=h.shape
    z=op(h,position_ids=pos,attention_mask=h.new_zeros(1,1,1,l))[0]
    msg=ga.self_attention(ga.layer_norm(z).reshape(n*l,1,d),mask=z.new_zeros(1,1,1,1))[0]
    return ff(z+msg.reshape_as(z))

def once(m,hist,M,K,check):
    x=torch.as_tensor(hist,device='cuda',dtype=torch.float32).transpose(1,2).reshape(-1,320)
    n=len(x)
    a,_,ls=m._prepare_patched_context(x,None)
    assert a.shape==(n,20,48)
    pad=lambda v:torch.nn.functional.pad(v.flatten(1),(8,8)).reshape(n,21,16)
    tb=(torch.arange(-328,8,device=x.device).float()/m.chronos_config.time_encoding_scale).reshape(1,21,16)
    b=torch.cat([tb.expand(n,-1,-1),pad(a[:,:,16:32]),pad(a[:,:,32:])],-1)
    f=m._prepare_patched_future(None,None,ls,30,n)[0]
    reg=m.shared(torch.full((n,1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
    common=torch.cat([reg,m.input_patch_embedding(f)],1)
    a0=torch.cat([m.input_patch_embedding(a),common],1)
    b0=torch.cat([m.input_patch_embedding(b),common],1)
    pa=torch.arange(51,device=x.device).float()[None]
    pb=torch.cat([torch.arange(21,device=x.device).float()-.5,pa[0,20:]])[None]
    if check:
        assert torch.equal(pb[:,21:],pa[:,20:])
        assert torch.equal(pb[:,1:20],(pa[:,:19]+pa[:,1:20])/2)
        assert torch.all(b[:,:,32:].sum((1,2))==320)
        for k in (0,16,32):
            assert torch.equal(a[:,:,k:k+16].flatten(1),b[:,:,k:k+16].flatten(1)[:,8:-8])
    layers=m.encoder.block
    assert len(layers)==12
    ha=block(layers[0],a0,pa)
    hb=block(layers[0],b0,pb)
    A=ha[:,:20]-a0[:,:20]
    B=hb[:,1:20]-b0[:,1:20]
    err=B-M@A
    U=A+K@err
    V=M@U
    ia=ha.clone();ib=hb.clone()
    ia[:,:20]=a0[:,:20]+U
    ib[:,1:20]=b0[:,1:20]+V
    if check:
        assert torch.equal(ia[:,20:],ha[:,20:]) and torch.equal(ib[:,20:],hb[:,20:])
        assert torch.equal(ib[:,:1],hb[:,:1])
        test=(U-A)+M.T@(V-B)
        assert test.abs().max()<2.e-5*(1.+A.abs().max()+B.abs().max())
        gram=torch.eye(20,dtype=torch.float64,device=x.device)+M.double().T@M.double()
        ref=torch.linalg.solve(gram,A[:3].double()+M.double().T@B[:3].double())
        assert torch.allclose(ref,U[:3].double(),atol=2.e-5,rtol=2.e-5)
    def decode(h,pos):
        for layer in layers[1:]:
            h=block(layer,h,pos)
        z=m.output_patch_embedding(m.encoder.final_layer_norm(h[:,-30:])).reshape(-1,30,21,16)[:,:,10]
        return m.instance_norm.inverse(z.reshape(-1,480),ls).reshape(-1,3,30,16).mean(-1).transpose(1,2)
    # A is already available from S49. Replay a batch to check the native implementation.
    native=decode(ha,pa).cpu().numpy() if check else None
    rawB=decode(hb,pb)
    paired=(decode(ia,pa)+decode(ib,pb))/2
    return torch.stack([rawB,paired]).cpu().numpy(),native,float(err.square().mean().sqrt())

@torch.inference_mode()
def main(card):
    source=proof();s.frozen()
    assert tuple(seeds)==s.seeds and torch.cuda.device_count()==1
    tag=s.tags[card]
    print('device',torch.cuda.get_device_name(0),tag,source)
    d=s.old.sample(tag);ix=s.select(d,tag)
    h=s.inputs(d,ix);long=d['p'][ix]==2
    assert np.array_equal(h,d['x'][ix,:320,1:]-d['driver'][ix,:320])
    active=long&d['active'][ix]
    assert [long.sum(),active.sum()]==[[17708,533],[17652,504]][card]
    del d
    M,K=geom()
    for j in (1,2,3,0):
        key=s.changed[j]
        dest=R/f'{tag}_{key}.npz'
        take=np.flatnonzero(long if j==0 else active)
        if dest.exists():
            with np.load(dest) as v:
                assert str(v['source'])==source and np.array_equal(take,v['take'])
            print('reuse',key)
            continue
        cache=s.fixed_net(tag,ix,key)[0]
        m=net21(j)
        assert list(m.chronos_config.quantiles).index(.5)==10
        start=time.monotonic();out=[];norm=[]
        for off in range(0,len(take),96):
            idx=take[off:off+96]
            v,replay,nr=once(m,h[idx],M,K,off==0)
            if off==0:
                check=abs(replay-cache[idx]).max()
                print('check',key,check,nr)
                assert check<.003
            assert np.isfinite(v).all() and np.isfinite(nr)
            v[0]=(v[0]+cache[idx])/2
            out.append(v);norm.append(nr)
            if off%1920==0:print('progress',key,off+len(idx),round(time.monotonic()-start,1))
        y=np.concatenate(out,axis=1)
        assert y.shape==(2,len(take),30,3) and max(norm)>0 and proof()==source
        s.save(dest,source=source,take=take,y=y,replay=check,rms=norm)
        print('complete',key,len(take),round(time.monotonic()-start,1))
        del m
    print('DONE')
if __name__=='__main__':main(int(sys.argv[1]))
