"""Only 12 full encoder blocks change. S52 remains read-only."""
import sys,time
from common53 import *
from probe52 import (torch,net21,model_seeds,robust,replay,BATCH,probe,Ridge,tensors,
                     readout,pack,unpack)

def encoder(pos,mode,card):
    assert list(seeds)==model_seeds and 1<=pos<=3
    m=net21(0)
    rand=net21(pos)
    assert m.model_dim==768 and len(m.encoder.block)==len(rand.encoder.block)==12
    assert not m.training and not rand.training
    del m.output_patch_embedding,rand.output_patch_embedding
    before=m.state_dict()
    block='encoder.block.'
    outside={k:t.clone() for k,t in before.items() if not k.startswith(block)}
    for prefix in ('input_patch_embedding.','shared.','encoder.final_layer_norm.'):
        assert any(k.startswith(prefix) for k in outside)
    random=rand.state_dict()
    changes=[sum(not torch.equal(t,random[k]) for k,t in before.items()
                 if k.startswith(f'{block}{i}.')) for i in range(12)]
    assert min(changes)>0
    m.encoder.block.load_state_dict(rand.encoder.block.state_dict(),strict=True)
    assert m.state_dict().keys()==random.keys()
    for k,t in m.state_dict().items():
        assert torch.equal(t,random[k] if k.startswith(block) else outside[k])
        assert torch.isfinite(t).all()
    report=np.array([len(outside),len(random)-len(outside),*changes])
    path=R/f'swap_{mode}_{card}_{pos}.npz'
    if path.exists():
        with np.load(path) as f:
            assert str(f['code'])==code() and np.array_equal(f['report'],report)
    else:save(path,report=report,code=code())
    print('SWAP',pos,report.tolist(),flush=True)
    del before,random,outside,rand
    assert not hasattr(m,'output_patch_embedding')
    assert not any('output_patch_embedding' in k for k in m.state_dict())
    assert all(not x.requires_grad for x in m.parameters())
    times={l:torch.arange(l,device='cuda')[None].float() for l in (51,11)}
    single=torch.zeros(1,1,1,1,device='cuda')
    def branch(x,k,native):
        n=len(x)
        if native:
            r,ls,_,_=m.encode(context=x,group_ids=torch.arange(n,device='cuda'),num_output_patches=k)
            z=r[0][:,-k:]
        else:
            a,_,ls=m._prepare_patched_context(x,None)
            f=m._prepare_patched_future(None,None,ls,k,n)[0]
            reg=m.shared(torch.full((n,1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
            z=torch.cat([m.input_patch_embedding(a),reg,m.input_patch_embedding(f)],1)
            l=z.size(1)
            assert l==(51 if k==30 else 11)
            mask=z.new_zeros(1,1,1,l)
            for layer in m.encoder.block:
                op,ga,ff=layer.layer
                b=op(z,position_ids=times[l],attention_mask=mask)[0]
                # Singleton groups give one key per group at every temporal position.
                u=ga.layer_norm(b).reshape(n*l,1,768)
                v=ga.self_attention(u,mask=single)[0]
                z=ff(b+v.reshape_as(b))
            z=m.encoder.final_layer_norm(z[:,-k:])
        assert z.shape==(n,k,768)
        return z.reshape(-1,3,k,768),*(s.reshape(-1,3,1,1) for s in ls)
    def run(history,native=False):
        assert history.shape[1:]==(320,3) and history.dtype==np.float32
        x=torch.as_tensor(history,device='cuda').transpose(1,2).reshape(-1,320)
        return branch(x,30,native),branch(x.reshape(-1,64,5).mean(2),6,native)
    return run

def fit_map(key,k,a,run,previous):
    path=R/f'head_{key}_{k}.npz'
    if not path.exists():
        h,y,g=training(k,a)
        n=len(g)
        w=old.weights(g)
        assert h.shape==(n,320,3) and y.shape==(n,30,3)
        assert all(abs(w[g==u].sum()-1/len(set(g)))<1e-12 for u in set(g))
        acc=[Ridge(30),Ridge(6)]
        output={}
        if k==4:
            # Predict each held-out segment using only the other three folds.
            # This single pass also supplies training statistics for the final evaluation maps.
            assert len(previous)==4 and len(g)==8719
            oof=np.empty((2,n,30,3))
            seen=np.zeros(n,int)
            index=np.argsort(a['fold'],kind='stable')
            heads=[tensors(x) for x in previous]
        else:index=np.arange(n)
        for start in range(0,n,BATCH):
            ix=index[start:start+BATCH]
            states=run(h[ix])
            if k==4:
                for f in np.unique(a['fold'][ix]):
                    z=np.flatnonzero(a['fold'][ix]==f)
                    take=torch.as_tensor(z,device='cuda')
                    subset=tuple(tuple(q.index_select(0,take) for q in branch) for branch in states)
                    oof[:,ix[z]]=readout(subset,heads[f])
                    seen[ix[z]]+=1
            target,weight=tensors((y[ix],w[ix]))
            for stats,branch in zip(acc,states):stats.ingest(branch,target,weight)
        assert all(x.n==n for x in acc)
        values=[];gaps=[]
        for x in acc:
            m,b,e=x.solve()
            values.extend([m,b])
            gaps.append(e)
        if k==4:
            assert np.all(seen==1) and np.isfinite(oof).all()
            output=dict(oof=oof,seen=seen)
        checks=[n,len(set(g)),*gaps]
        save(path,model=key,fold=k,code=code(),checks=checks,**pack(values),**output)
        print('LINEAR',key,k,n,*gaps,flush=True)
    else:print('cached',key,k,flush=True)
    with np.load(path) as p:
        assert str(p['code'])==code() and str(p['model'])==key and int(p['fold'])==k
        extra=p['oof'] if k==4 else None
        if k==4:assert np.all(p['seen']==1)
        return unpack(p),p['checks'],extra

def fit_one(key,a,run):
    if weight_path(key).exists():
        fit(key)
        return
    audit=probe(run,a['h'])
    print('ENCODER',key,audit,flush=True)
    maps=[];rows=[]
    for k in range(5):
        val,chk,extra=fit_map(key,k,a,run,maps)
        rows.append(chk)
        maps.append(val)
    beta,pred=robust(a,extra)
    gap=np.max(abs(replay(a,extra,beta)-pred))
    assert gap<1e-7 and beta.shape==(3,30,48)
    save(weight_path(key),model=key,code=code(),beta=beta,checks=np.array(rows),
         audit=audit,replay=gap,**pack(maps[-1]))
    print('FIT',key,gap,flush=True)

def evaluate_one(key,run,tests):
    b=fit(key)
    theta=tensors(unpack(b))
    for tag,(ix,h) in tests.items():
        path=out_path(key,tag)
        if path.exists():
            output(key,tag,ix)
            continue
        checks=probe(run,h)
        j=np.linspace(0,len(h)-1,13,dtype=int)
        control=readout(run(h[j],True),theta)
        out=np.empty((2,len(h),30,3))
        for start in range(0,len(h),BATCH):
            data=h[start:start+BATCH]
            out[:,start:start+len(data)]=readout(run(data),theta)
            if start%8192==0:print('TEST',key,tag,start,len(h),flush=True)
        err=abs(out[:,j]-control).max()
        assert np.isfinite(out).all() and err<.003,(key,tag,err)
        save(path,code=code(),model=key,tag=tag,fit=old.sig(weight_path(key)),ix=ix,
             outputs=out,checks=np.r_[checks,err])
        print('OUTPUT',key,tag,err,flush=True)

def seal():
    ready()
    for key in hybrids:fit(key)
    dest=R/'frozen.npz'
    if not dest.exists():
        save(dest,code=code(),source=old.sig(*(weight_path(m) for m in hybrids)))
    frozen()
    print('ALL_FROZEN',flush=True)

@torch.inference_mode()
def main(mode,card):
    guard=lock(f'worker{card}')
    assert card in (0,1) and torch.cuda.device_count()==1
    ready()
    with np.load(origin.R/'prepared.npz') as p:
        assert str(p['checkpoint'])==old.sig(Path('models/chronos-2/model.safetensors'))
        if mode=='evaluate':assert str(p['data'])==old.sig(old.O/'episodes.npz',old.O/'offset.npz')
    if mode=='train':a=dataset()
    elif mode=='evaluate':
        frozen()
        tests={}
        for tag in tags:
            d=old.sample(tag)
            ix=select(d,tag)
            tests[tag]=(ix,inputs(d,ix))
            del d
    else:raise ValueError(mode)
    # Each worker prepares two disjoint folds for seed 789, then owns a whole seed.
    # Worker zero alone constructs the 789 out-of-fold estimates and regression.
    if mode=='train':
        key=hybrids[2]
        parts=(0,1) if card==0 else (2,3)
        if not all((R/f'head_{key}_{k}.npz').exists() for k in parts):
            run=encoder(3,mode,card)
            for k in parts:fit_map(key,k,a,run,[])
            del run
        own=hybrids[card]
        if not weight_path(own).exists():
            fit_one(own,a,encoder(card+1,mode,card))
        else:fit(own)
        if card==0 and not weight_path(key).exists():
            for k in range(4):
                if not (R/f'head_{key}_{k}.npz').exists():
                    raise RuntimeError(f'incomplete worker fold {k}')
            fit_one(key,a,encoder(3,mode,card))
    else:
        # The two time grids for seed 789 go to different cards.
        for pos in (card+1,3):
            subset=tests if pos!=3 else {tags[card]:tests[tags[card]]}
            key=hybrids[pos-1]
            if all(out_path(key,t).exists() for t in subset):
                for tag in subset:output(key,tag,subset[tag][0])
            else:evaluate_one(key,encoder(pos,mode,card),subset)
    print('FINISHED',mode,card,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:main(sys.argv[1],int(sys.argv[2]))
