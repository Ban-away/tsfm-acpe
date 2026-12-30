"""Separate mean and transient state inside the last feed-forward residual block."""
from common58 import *
import learner47,time
from encode21 import net21,torch
from fit46 import solve
from split45 import apply

def refit(k):
    dst=work/f'fold{k}.npz'
    if dst.exists():
        with np.load(dst) as f:assert str(f['src'])==stamp()
        return
    a=s.fitted_data()
    tr,te,_=s.s51.fold(k,a)
    i=a['fit'];g=a['g']
    d=old.sample('original')
    assert np.array_equal(d['g'][i],g) and (d['p'][i]==0).all()
    with np.load('runs/s36_codex/bench.npz') as f:src=np.unique(f['g'][f['p']==0])
    ids=set(src)-set(src[k::4])
    assert len(ids)==21 and not ids&set(g[te]) and set(g[tr])<=ids
    with np.load('runs/s45_codex/path.npz') as f:K,B=f['K'][k],f['B'][k]
    v=np.concatenate([apply(d,i[j:j+192],K,B).astype('f') for j in range(0,len(i),192)])
    gap=abs(v[te]-d['driver'][i[te]]).max()
    assert gap<.001
    v[te]=d['driver'][i[te]]
    x=d['x'][i];c=d['c'][i]
    del d
    u=dict(x=x,c=c,driver=v)
    p,h,z,b,y=s.pieces(u)
    hist=x[:,:320,1:]-v[:,:320]
    X=dict(a=p,long=h,z=z,v=b,h=hist)
    with np.load(old.R/f'fold{k}.npz') as f:
        assert np.array_equal(i[tr],f['train']) and np.array_equal(i[te],f['test'])
        diff=abs(hist[tr]-f['history']).max()
        assert diff<.001 and abs(y[tr]-f['target']).max()<.001
    for name,value in X.items():assert np.array_equal(value[te],a[name][te])
    assert np.array_equal(y[te],a['y'][te])
    # Full fold map cannot change a single historical input when the future is removed.
    vv=np.concatenate([apply(dict(x=x[:,:320],c=c),te[j:j+192],K,B) for j in range(0,len(te),192)])
    cut=abs(vv-v[te,:320]).max()
    assert cut<.001
    out0=[];err=0.
    for j,L in enumerate((3.,1.,.15)):
        H,Q=s.design(X,None,j,'history_tail')
        # slice before solve, so neither the scaler nor weights can use held groups
        val,beta=solve(H[tr],Q[tr],y[tr,:,j],g[tr],np.ones(len(tr),bool),L)
        err=max(err,abs(val-s.predict(H[tr],Q[tr],beta)).max())
        out0.append(beta)
    assert err<1e-7
    z0=y[te]-s.apply({name:v[te] for name,v in X.items()},None,'history_tail',np.stack(out0))
    assert np.isfinite(z0).all()
    stats=np.r_[len(tr),len(te),len(ids),len(set(g[te])),0,gap,diff,cut,err]
    s.save(dst,idx=te,src=stamp(),beta=np.stack(out0),r=z0,stats=stats)
    print('OOF',k,stats,flush=True)

def forward(m,hist):
    X=torch.as_tensor(hist,device='cuda',dtype=torch.float32).transpose(1,2).reshape(-1,320)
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
    pred=h[:,-30:]
    y0=ff(pred)
    def decode(u):
        y=m.output_patch_embedding(m.encoder.final_layer_norm(u)).reshape(n,30,21,16)[:,:,10]
        return m.instance_norm.inverse(y.reshape(n,480),ls).reshape(-1,3,30,16).mean(-1).transpose(1,2)
    mean=lambda h:h.mean(1,keepdim=True)
    persistent=ff(mean(pred))
    transient=y0-mean(y0)
    separated=transient+persistent
    check=(mean(separated)-persistent).abs().max()
    assert check<.003 and (separated-y0-mean(separated-y0)).abs().max()<.003
    return decode(y0).cpu().numpy(),decode(separated).cpu().numpy(),float(check)

@torch.inference_mode()
def worker(stage,card):
    assert torch.cuda.device_count()==1 and card in (0,1)
    src=start()
    print('DEVICE',card,torch.cuda.get_device_name(0),flush=True)
    if stage=='fit':
        for k in range(card,4,2):refit(k)
    for tag in dict(fit=['fit'],cal=['cal'],late=tags)[stage]:
        if tag=='fit':
            a=s.fitted_data();ix=a['fit'];h=a['h']
        else:
            d=old.sample('original' if tag=='cal' else tag)
            ix=calix(d) if tag=='cal' else s.select(d,tag)
            h=s.inputs(d,ix)
            del d
        assert h.shape==(len(ix),320,3)
        for key in changed[card::2]:
            if path(tag,key).exists():
                read(tag,key,ix);continue
            base=(raw(key,a) if tag=='fit' else calnet(key,ix,src) if tag=='cal' else s.fixed_net(tag,ix,key))[0]
            m=net21(changed.index(key))
            assert list(m.chronos_config.quantiles).index(.5)==10
            n=len(ix);y=np.empty((n,30,3),'f');err=proof=0.
            for j in range(0,n,128):
                z=slice(j,j+128)
                replay,y[z],ck=forward(m,h[z])
                proof=max(proof,ck)
                err=max(err,abs(replay-base[z]).max())
                assert err<.003 and np.isfinite(y[z]).all(),(tag,key,j,err)
                if j%8192==0:print(tag,key,j,n,flush=True)
            stats=np.r_[n,card,err,proof,abs(y-base).mean((0,1))]
            s.save(path(tag,key),src=stamp(),idx=ix,y=y,key=key,tag=tag,stats=stats)
            print('DONE',tag,key,err,flush=True)
            del m,base,y
if __name__=='__main__':worker(sys.argv[1],int(sys.argv[2]))
