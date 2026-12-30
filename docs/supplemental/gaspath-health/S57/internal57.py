"""One exact singleton-group reconstruction through layer 12, shared by I and O."""
from common57 import *
import learner47, time
from encode21 import net21,torch

def operator(u,h):
    # u and q are in the same physical scale. Residualize only on the history.
    t=torch.arange(20,device=u.device,dtype=u.dtype)-9.5
    a=u[:,:20]
    c=a-a.mean(1,keepdim=True)-(a*t).sum(1,keepdim=True)*t/t.square().sum()
    energy=c.square().sum(1,keepdim=True)
    r=(energy/20).sqrt()
    slope=torch.bmm(c[:,None,:],h[:,:20])/(energy[:,:,None]+20.)
    q0=u[:,20:].clamp(-r,r)
    return q0[:,:,None]*slope,c,r

def test():
    t=torch.arange(50,dtype=torch.float64,device='cuda')
    u=torch.stack([t,torch.ones_like(t),t.sin()])
    a=torch.arange(51,dtype=torch.float64,device='cuda')[None,:,None].expand(3,-1,2)
    M,c,r=operator(u,a)
    assert M.abs().max()<1e-11 and c[:2].abs().max()<1e-11
    assert max(c.sum(1).abs().max(),(c*t[:20]).sum(1).abs().max())<1e-11
    x=a.sin()
    M,c,r=operator(u,x)
    assert M[:2].abs().max()==0 and M[2].abs().max()>0
    assert (M-operator(u,x+a)[0]).abs().max()<1e-11
    w=u.clone();w[:,26:]+=100
    assert torch.equal(M[:,:6],operator(w,x)[0][:,:6])
    return float((c*t[:20]).sum(1).abs().max())

def forward(m,hist,power):
    X=torch.as_tensor(hist,device='cuda',dtype=torch.float32).transpose(1,2).reshape(-1,320)
    U=torch.as_tensor(power,device='cuda',dtype=torch.float32).transpose(1,2).reshape(-1,50)
    n=len(X)
    a,_,ls=m._prepare_patched_context(X,None)
    f=m._prepare_patched_future(None,None,ls,30,n)[0]
    reg=m.shared(torch.full((n,1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
    h=torch.cat([m.input_patch_embedding(a),reg,m.input_patch_embedding(f)],1)
    assert h.shape==(n,51,768) and len(m.encoder.block)==12
    pos=torch.arange(51,device='cuda')[None].float()
    mask=h.new_zeros(1,1,1,51); single=h.new_zeros(1,1,1,1)
    for j,block in enumerate(m.encoder.block):
        op,ga,ff=block.layer
        z=op(h,position_ids=pos,attention_mask=mask)[0]
        msg=ga.self_attention(ga.layer_norm(z).reshape(n*51,1,768),mask=single)[0]
        h=z+msg.reshape_as(z)
        if j<11:h=ff(h)
    add,c,r=operator(U,h)
    pred=h[:,-30:]
    y0=ff(pred)
    def decode(u):
        y=m.output_patch_embedding(m.encoder.final_layer_norm(u)).reshape(n,30,21,16)[:,:,10]
        return m.instance_norm.inverse(y.reshape(n,480),ls).reshape(-1,3,30,16).mean(-1).transpose(1,2)
    vals=torch.stack([decode(y0),decode(ff(pred+add)),decode(y0+add)])
    rms=add.square().mean((1,2)).sqrt().reshape(-1,3)
    return vals.cpu().numpy(),rms.cpu().numpy(),r.reshape(-1,3).cpu().numpy()

@torch.inference_mode()
def worker(stage,card):
    assert torch.cuda.device_count()==1 and card in (0,1)
    source=start()
    proof=test()
    print('DEVICE',card,torch.cuda.get_device_name(0),'orthogonality',proof,flush=True)
    for tag in (['cal'] if stage=='cache' else tags):
        todo=changed[card::2]
        if all(path(tag,k).exists() for k in todo):continue
        d=old.sample('original' if tag=='cal' else tag)
        ix=calix(d) if tag=='cal' else s.select(d,tag)
        h=s.inputs(d,ix)
        u=d['driver'][ix].astype(float).reshape(len(ix),50,16,3).mean(2)/amp
        assert len(ix)=={'cal':7859,'original':17897,'other':17840}[tag]
        del d
        for key in todo:
            if path(tag,key).exists():
                read(tag,key,ix)
                continue
            m=net21(changed.index(key))
            assert list(m.chronos_config.quantiles).index(.5)==10
            base=(calnet(key,ix,source) if tag=='cal' else s.fixed_net(tag,ix,key))[0]
            n=len(ix);y=np.empty((2,n,30,3),'f')
            mag=np.empty((n,3));span=np.empty((n,3))
            err=0.;tic=time.monotonic()
            for j in range(0,n,128):
                z=slice(j,j+128)
                results,mag[z],span[z]=forward(m,h[z],u[z])
                err=max(err,abs(base[z]-results[0]).max())
                assert err<.003 and np.isfinite(results).all(),(tag,key,j,err)
                y[:,z]=results[1:]
                if j%4096==0:print(tag,key,j,n,round(time.monotonic()-tic,2),flush=True)
            stats=np.r_[n,card,err,proof,mag.mean(0),np.mean(span<1.,axis=0),
                         abs(y[0]-base).mean((0,1)),abs(y[1]-base).mean((0,1))]
            s.save(path(tag,key),src=stamp(),idx=ix,y=y,key=key,tag=tag,stats=stats)
            print('DONE',tag,key,err,flush=True)
            del m,base,y
if __name__=='__main__':worker(sys.argv[1],int(sys.argv[2]))
