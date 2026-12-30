"""Paired segment bootstrap with a separate direct-draw check."""
from common59 import *
from internal59 import sig
from functools import lru_cache
@lru_cache(None)
def draws(n):return np.random.default_rng(4601).integers(n,size=(5000,n))
def ci(x):
    n=len(x)
    a=q.boot(n)@x
    b=x[draws(n)].mean(1)
    assert abs(a-b).max()<1e-10
    return np.quantile(b,[.025,.975],axis=0)
def main():
    start();sealed()
    E=[];G=[];M=[];X=[];V=[];A=[]
    ref=csv(s.D,'effects').set_index(['clock','condition','control'])
    phys=csv(s.D,'path').set_index(['clock','condition','control','channel'])
    prev=csv(D,'metrics').set_index(['clock','subset','model'])
    for card,tag in enumerate(tags):
        with np.load(work/(tag+'.npz')) as file:
            assert str(file['src'])==sig() and int(file['card'])==card
            a=dict(file)
        err=0.;aux=0.
        for c in conds:
            w,n=a[c+'_n'];meta=[tag,c,w,n]
            data={m:a[c+'_'+m] for m in allmodels}
            full=c in ('all480','active480')
            for m,u in data.items():
                assert u.shape==(n,46 if full else 8)
                if m not in nets:assert np.array_equal(u[:,:4],u[:,4:8])
                if full:
                    oldv=prev.loc[(tag,c[:-3],m),list(measures)].to_numpy(float)
                    aux=max(aux,abs(oldv-u[:,16:23].mean(0)).max())
                    if m in nets:
                        for j,h in enumerate(channels[:3]):
                            V.append([*meta,m,h,*u[:,[37+j,40+j,43+j]].mean(0)])
            for outcome,off in [('block',0)]+([('signed',8)] if full else []):
                d=data[pre][:,off:off+4]
                flat=data[pre][:,off+4:off+8]
                gain=flat-d
                for m,u in data.items():
                    x=u[:,off:off+4];z=u[:,off+4:off+8]
                    diff=z-x
                    L=ci(diff)
                    if m in nets:
                        for j,h in enumerate(channels):
                            dx=x[:,j].mean();fx=z[:,j].mean()
                            E.append([*meta,outcome,m,h,dx,fx,1-dx/fx,diff[:,j].mean(),*L[:,j]])
                    if m==pre:continue
                    advantage=x-d;remain=z-flat;loss=advantage-remain
                    assert abs(loss-(gain-diff)).max()<1e-10
                    C=ci(advantage);B=ci(remain);H=ci(loss)
                    for j,h in enumerate(channels):
                        gap=advantage[:,j].mean()
                        G.append([*meta,outcome,m,h,1-d[:,j].mean()/x[:,j].mean(),gap,*C[:,j],
                           1-flat[:,j].mean()/z[:,j].mean(),remain[:,j].mean(),*B[:,j],loss[:,j].mean(),*H[:,j]])
                        if outcome=='block':
                            b=(ref.loc[(tag,c,m)] if j==3 else phys.loc[(tag,c,m,h)])
                            assert (int(b.windows),int(b.groups))==(w,n)
                            err=max(err,abs(np.array([d[:,j].mean(),x[:,j].mean(),1-d[:,j].mean()/x[:,j].mean(),-gap,-C[1,j],-C[0,j]])-b[['pretrained','baseline','reduction','delta','lo','hi']].to_numpy(float)).max())
            if not full:continue
            for m,u in data.items():
                for label,startcol in [('D',16),('F',23),('fixed',30)]:
                    if label!='D' and m not in nets:continue
                    X.append([*meta,m,label,*u[:,startcol:startcol+7].mean(0)])
                pairs=[]
                if m in nets:
                    pairs.extend([('own',u[:,16:23],u[:,23:30]),('fixed',u[:,16:23],u[:,30:37])])
                if m!=pre:pairs.append(('original',data[pre][:,16:23],u[:,16:23]))
                for mode,x,z in pairs:
                    delta=x-z
                    J=ci(delta)
                    for j,k in enumerate(measures):
                        M.append([*meta,m,mode,k,x[:,j].mean(),z[:,j].mean(),delta[:,j].mean(),*J[:,j]])
        assert max(err,aux)<1e-8
        A.append([tag,card,*a['checks'],float(a['power']),err,aux])
        print('REPLAY OK',tag,err,aux,flush=True)
    head='clock condition windows groups '
    table('loss',E,head+'outcome model channel D F reduction G lo hi')
    table('gaps',G,head+'outcome control channel reduction_D advantage lo_D hi_D reduction_F remaining lo_F hi_F interaction lo hi')
    table('monitor',M,head+'model mode metric candidate baseline delta lo hi')
    table('rates',X,head+'model mode '+' '.join(measures))
    table('transfer',V,head+'model channel fine coarse combined')
    table('audit',A,'clock gpu regression aggregation sealed_residual mean_error covariance power S54 S55')
if __name__=='__main__':main()
