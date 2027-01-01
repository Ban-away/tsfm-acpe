"""Extract one frozen feature set per arm. No labels, matches or readout fitting."""
from pathlib import Path
import hashlib, fcntl, sys
import numpy as np
from encode21 import net21,torch
from base21 import seeds
R=Path('runs/anchor01')
D=Path('reports/anchor01')
file=Path(__file__)
def signature():
    return hashlib.sha256(file.read_bytes()+(D/'protocol.md').read_bytes()).hexdigest()

def features(m,x,internal):
    # Native single series grouping at every site. No attention between examples.
    pc,_,ls=m._prepare_patched_context(x,None)
    fut=m._prepare_patched_future(None,None,ls,1,len(x))[0]
    reg=m.shared(torch.full((len(x),1),m.config.reg_token_id,dtype=torch.long,device=x.device))
    h=torch.cat([m.input_patch_embedding(pc),reg,m.input_patch_embedding(fut)],1)
    n,l,d=h.shape
    assert l==22 and len(m.encoder.block)==12
    pos=torch.arange(l,device=x.device)[None].float()
    mask=x.new_zeros(1,1,1,l)
    gm=x.new_zeros(1,1,1,1)
    avg=h[:,:20].mean(1,keepdim=True)
    drift=x.new_zeros(())
    def update(u):
        nonlocal drift
        if internal:
            # Project each update onto the temporal contrast subspace.
            u[:,:20]-=(u[:,:20]-h[:,:20]).mean(1,keepdim=True)
            drift=torch.maximum(drift,(u[:,:20].mean(1,keepdim=True)-avg).abs().amax())
        return u
    for block in m.encoder.block:
        att,group,ff=block.layer
        h=update(att(h,position_ids=pos,attention_mask=mask)[0])
        z=group.layer_norm(h).reshape(n*l,1,d)
        h=update(h+group.self_attention(z,mask=gm)[0].reshape_as(h))
        h=update(ff(h))
    return m.encoder.final_layer_norm(h[:,:20]),drift

def read(m,h):
    assert list(m.chronos_config.quantiles).index(.5)==10
    y=m.output_patch_embedding(h).reshape(len(h),20,21,16)[:,:,10]
    return y[:,-1]-y.mean(1)

@torch.inference_mode()
def run(card):
    lock=(R/f'gpu{card}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert seeds==[42,123,789] and not sys.flags.optimize
    xx=[];ts=[]
    for tag in ('episodes','offset'):
        with np.load('runs/s46_codex/'+tag+'.npz') as u:
            i=u['p']<3
            xx.append(u['x'][i,:320,1:].copy())
            ts.append(u['t'][i])
    x=np.concatenate(xx);t=np.concatenate(ts)
    assert len(t)==8719+7859+17708+17652 and len(np.unique(t))==len(t)
    assert np.isfinite(x).all() and abs(x[:,312:].mean(1)).max()<1e-3
    print('ready',card,len(t),torch.cuda.get_device_name(),flush=True)
    for j in ([0,3] if card==0 else [1,2]):
        arms=['external','internal'] if not j else ['rand'+str(seeds[j-1])]
        paths=[R/(k+'.npz') for k in arms]
        if all(p.exists() for p in paths):
            for p in paths:
                a=np.load(p)
                assert str(a['signature'])==signature() and np.array_equal(a['t'],t)
            continue
        m=net21(j)
        for key,path in zip(arms,paths):
            if path.exists():
                assert str(np.load(path)['signature'])==signature()
                continue
            internal=key!='external'
            batches=[];drifts=[]
            probe=torch.as_tensor(x[:6].copy(),device='cuda').transpose(1,2).reshape(-1,320)
            a0=read(m,m.encode(context=probe,num_output_patches=1)[0][0][:,:20])
            a1=read(m,features(m,probe,False)[0])
            check=float((a0-a1).abs().max())
            print(key,'native error',check,flush=True)
            assert check<.003
            for i in range(0,len(t),128):
                v=torch.as_tensor(x[i:i+128],device='cuda').transpose(1,2).reshape(-1,320)
                h,drift=features(m,v,internal)
                batches.append(read(m,h).reshape(-1,3,16).cpu().numpy())
                drifts.append(drift)
                if i%12800==0:print(key,i,flush=True)
            z=np.concatenate(batches)
            err=float(torch.stack(drifts).max())
            print(key,'max hidden drift',err,flush=True)
            assert err<.003 and np.isfinite(z).all()
            tmp=path.with_suffix('.part.npz')
            np.savez(tmp,z=z,t=t,signature=signature(),drift=err,native=check)
            tmp.replace(path)
        del m
if __name__=='__main__':run(int(sys.argv[1]))
