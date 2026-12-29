"""Read only saved coefficients. The intervention ends at the two inputs of each frozen readout."""
from common48 import *
from fit46 import pieces, blockcols
from transfer46 import predict
from evaluate47 import weights_for

def estimate(a,h,z,v,x,q):
    out=np.empty((len(a),30,3))
    for j in range(3):
        A,X=blockcols(a,h,z,v,j,None,"history" if h is not None else "common")
        if x is not None:
            X=np.concatenate([X,x[:,:,:,j].transpose(1,2,0)],2)
        assert q.shape==(3,30,A.shape[1]+X.shape[2]+1)
        out[:,:,j]=predict(A,X,q[j])
    return out

def coefficient(name):
    if name in (pre,"rand42","history"):
        card={pre:0,"rand42":1,"history":2}[name]
        with np.load(old.O/f"param{card}.npz") as b:
            return b["allfit_"+("parallel_rand" if name=="rand42" else name)]
    with np.load(old.R/("head_"+name+".npz")) as b:
        return b["beta"]

def delta_ci(x,y):
    u=x-y
    return [u.mean(),*np.quantile(weights_for(len(u))@u,[.025,.975]),int(np.sum(u<0))]

def pair(x,y):
    return [x.mean(),y.mean(),1-x.mean()/y.mean(),*delta_ci(x,y)]

def eval_clock(tag,rows):
    d=old.sample(tag)
    i=select(d,tag)
    g=d["g"][i]
    hi=d["active"][i]
    groups=(("first96",np.ones(len(i),bool),6,"all","risk1"),
            ("active480",hi,30,"active","risk"),("all480",np.ones(len(i),bool),30,"all","risk"))
    a,h,z,v,Y=[x[i] for x in pieces(d)]
    past=inputs(d,i)
    assert a.shape==(len(i),38) and h.shape==(len(i),80)
    assert np.array_equal(h[:,20:],past.reshape(len(i),20,16,3).mean(2).reshape(len(i),60))
    ph=h.copy()
    ph[:,20:]=flip(past).reshape(len(i),20,16,3).mean(2).reshape(len(i),60)
    assert np.array_equal(ph,np.c_[h[:,:20],h[:,35:50],h[:,20:35],h[:,50:]])
    # Neither the readout summary nor the power sequence is rebuilt from the permuted history.
    a.setflags(write=False);z.setflags(write=False);v.setflags(write=False)
    base=np.load(old.R/("base_"+tag+".npz"))
    assert abs(base["driver"][i]-Y).max()<1.e-8
    def intact(name):
        if name in base.files:return base[name][i]
        with np.load(old.R/("head_"+name+".npz")) as f:return Y-f[tag][i]
    def paired_residuals(name):
        ref=intact(name)
        if name in invariant:
            return np.stack([ref,ref])
        q=coefficient(name)
        if name=="history":
            left=estimate(a,h,z,v,None,q)
            right=estimate(a,ph,z,v,None,q)
            shift=np.einsum("nk,jtk->ntj",ph.astype(float)-h,q[:,:,39:119])
        else:
            raw=baseline(tag,name,i)
            mod,checks=get(tag,name,i)
            assert raw.shape==mod.shape==(2,len(i),30,3)
            rows["forward"].append([tag,name,len(i),*checks])
            left=estimate(a,None,z,v,raw,q)
            right=estimate(a,None,z,v,mod,q)
            u=mod.astype(float)-raw
            w=q[:,:,-2:].transpose(2,1,0)[:,None]*u
            shift=w.sum(0)
            if name==pre:
                # Same channel scales before/after multiplying by the original readout coefficients.
                tr=[*u,*w,shift,abs(Y-right)-abs(Y-left)]
                for cond,mask,b,_,_ in groups:
                    def reduce(x):
                        return old.by((abs(x[mask,:b])/old.amp).mean((1,2)),g[mask]).mean()
                    rows["path"].append([tag,cond,*(reduce(x) for x in tr)])
        e1=abs(Y-left-ref).max()
        e2=abs((right-left)-shift).max()
        assert max(e1,e2)<1.e-7,(name,e1,e2)
        rows["replay"].append([tag,name,e1,e2])
        return np.stack([ref,Y-right])
    losses={}
    def store_loss(name,r):
        assert np.isfinite(r).all()
        for cond,mask,b,_,_ in groups:
            e=(abs(r[:,mask,:b])/old.amp).mean((2,3)).T
            losses[name,cond]=old.by(e,g[mask])
    for name in (pre,"history",*invariant):
        store_loss(name,paired_residuals(name))
    for family in families:
        avg=0.
        for seed in seeds:
            key=family+str(seed)
            x=paired_residuals(key)
            store_loss(key,x)
            avg=avg+x/3.
        store_loss(family+"_ensemble",avg)
        for cond,*_ in groups:
            losses[family+"_mean",cond]=np.mean([losses[family+str(s),cond] for s in seeds],0)
    base.close()
    archive=pd.read_csv(old.D/"contrast.csv")
    methods=(pre,)+controls+keys[1:]
    for cond,mask,b,sub,m in groups:
        y=losses[pre,cond]
        idcols=[tag,cond,mask.sum(),len(y)]
        original=archive[(archive["sample"]==tag)&(archive.phase=="late")&
                         (archive.subset==sub)&(archive.metric==m)].set_index("control")
        worst=0.
        for name in methods:
            x=losses[name,cond]
            rows["order"].append([*idcols,name,*pair(x[:,0],x[:,1])])
            if name==pre:continue
            keys0=["candidate","baseline","relative_reduction","delta","lo","hi","lower"]
            diffs=abs(original.loc[name,keys0].to_numpy(float)-pair(y[:,0],x[:,0]))
            worst=max(worst,max(diffs))
            assert max(diffs)<1.e-8 and len(x)==original.loc[name,"groups"],(name,diffs)
            rows["remaining"].append([*idcols,name,*pair(y[:,1],x[:,1])])
            # Change in the pre-vs-control contrast, paired within each operating segment.
            rows["interaction"].append([*idcols,name,*delta_ci(y[:,0]-y[:,1],x[:,0]-x[:,1])])
        rows["reference"].append([*idcols,len(methods)-1,worst])
    print("reconstructed",tag,flush=True)

def main():
    ready()
    idcols="clock condition windows groups "
    cols={"order":idcols+"method intact swapped reduction delta lo hi lower",
          "remaining":idcols+"control pretrained alternative reduction delta lo hi lower",
          "interaction":idcols+"control delta lo hi lower",
          "path":"clock condition fine_raw coarse_raw fine_weighted coarse_weighted combined abs_loss_change",
          "reference":idcols+"contrasts max_error",
          "forward":"clock model windows changed mean_error variance_error probes original_error solo_error batch_error",
          "replay":"clock model intact_error displacement_error"}
    rows={k:[] for k in cols}
    for tag in tags:eval_clock(tag,rows)
    for k,col in cols.items():write(k,rows[k],col)

if __name__=="__main__":main()
