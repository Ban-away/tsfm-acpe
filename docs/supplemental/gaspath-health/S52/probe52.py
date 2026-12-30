"""S52. The original quantile projection is removed before any encoding."""
import sys,time
from common52 import *
import learner47
from encode21 import torch,net21
from base21 import seeds as model_seeds
from fit51 import train as robust,apply as replay
BATCH=128
LAMBDA=.0053

def encoder(pos):
    assert list(seeds)==model_seeds
    m=net21(pos)
    assert m.model_dim==768 and len(m.encoder.block)==12 and not m.training
    del m.output_patch_embedding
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

def probe(run,h):
    j=np.linspace(0,len(h)-1,13,dtype=int)
    a=h[j]
    native=run(a,True)
    same=run(a)
    blocks=[run(a[:7]),run(a[7:])]
    err=batch=cross=0.
    for b in range(2):
        for col,v in enumerate(same[b]):
            err=max(err,(v-native[b][col]).abs().max().item())
            batch=max(batch,(v-torch.cat([r[b][col] for r in blocks])).abs().max().item())
        assert same[b][2].min().item()>0
    for channel in range(3):
        xp=np.roll(a,1,axis=0)
        xp[:,:,channel]=a[:,:,channel]
        other=run(xp)
        for b in range(2):
            cross=max(cross,(same[b][0][:,channel]-other[b][0][:,channel]).abs().max().item())
    assert max(err,batch,cross)<.003 and cross==0.,(err,batch,cross)
    return np.array([len(j),err,batch,cross,0.])

class Ridge:
    """Sufficient statistics centered on a training row to avoid subtracting large raw moments."""
    def __init__(self,k):
        self.k=k
        self.d=30//k
        self.frame=None
        self.gram=torch.zeros(769,769+self.d,device='cuda',dtype=torch.float64)
        self.n=0
    def ingest(self,states,y,w):
        h,mu,sd=states
        n=len(h)
        x=h.reshape(-1,768).double()
        if self.frame is None:self.frame=x[0].clone()
        a=torch.cat([torch.ones_like(x[:,:1]),x-self.frame],dim=1)
        t=((y.transpose(1,2).reshape(n,3,self.k,self.d)-mu.double())/sd.double()).reshape(-1,self.d)
        weight=w.repeat_interleave(3*self.k)/(3*self.k)
        self.gram+=(a.T*weight)@torch.cat([a,t],dim=1)
        self.n+=n
    def solve(self):
        G=self.gram
        assert abs(G[0,0].item()-1)<1e-10 and torch.isfinite(G).all()
        mean=G[0,1:769]/G[0,0]
        target=G[0,769:]/G[0,0]
        xx=G[1:,1:769]-torch.outer(G[1:,0],mean)
        xy=G[1:,769:]-torch.outer(G[1:,0],target)
        assert xx.diagonal().min().item()>-1e-10
        sd=xx.diagonal().clamp_min(1e-12).sqrt()
        lhs=(xx+xx.T)*.5/sd[:,None]/sd[None,:]
        lhs.diagonal().add_(LAMBDA)
        rhs=xy/sd[:,None]
        beta=torch.linalg.solve(lhs,rhs)
        gap=((lhs@beta-rhs).norm()/rhs.norm().clamp_min(1e-14)).item()
        assert gap<1e-7 and torch.isfinite(beta).all()
        # Store standardized parameters. The intercept and scales are defined by training rows only.
        mat=torch.cat([torch.stack([mean+self.frame,sd],dim=1),beta],dim=1)
        return mat.cpu().numpy(),target.cpu().numpy(),gap
def tensors(values):
    return tuple(torch.as_tensor(v,dtype=torch.float64,device='cuda') for v in values)
def readout(states,weights):
    outs=[]
    for branch,(h,mu,sd) in enumerate(states):
        w,b=weights[2*branch:2*branch+2]
        z=((h.double()-w[:,0])/w[:,1])@w[:,2:]+b
        out=(z*sd.double()+mu.double()).reshape(len(h),3,30).transpose(1,2)
        outs.append(out)
    y=torch.stack(outs).cpu().numpy()
    assert np.isfinite(y).all()
    return y

def pack(values):return dict(zip(('fine','fine_y','coarse','coarse_y'),values))
def unpack(p):return tuple(p[n] for n in ('fine','fine_y','coarse','coarse_y'))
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
    for key in changed:fit(key)
    dest=R/'frozen.npz'
    if not dest.exists():
        save(dest,code=code(),source=old.sig(*(weight_path(m) for m in changed)))
    frozen()
    print('ALL_FROZEN',flush=True)

@torch.inference_mode()
def main(mode,card):
    guard=lock(f'worker{card}')
    assert card in (0,1) and torch.cuda.device_count()==1
    ready()
    with np.load(R/'prepared.npz') as p:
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
    for pos in (card,card+2):
        key=changed[pos]
        start=time.monotonic()
        if mode=='train' and weight_path(key).exists():
            fit(key)
            continue
        if mode=='evaluate' and all(out_path(key,t).exists() for t in tags):
            for tag in tags:output(key,tag,tests[tag][0])
            continue
        run=encoder(pos)
        if mode=='train':fit_one(key,a,run)
        else:evaluate_one(key,run,tests)
        print('DONE',key,round(time.monotonic()-start,1),flush=True)
        del run
    print('FINISHED',mode,card,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:main(sys.argv[1],int(sys.argv[2]))
