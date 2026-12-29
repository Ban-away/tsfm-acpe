"""Independent check by shifting cached residuals. No forward pass, refit or threshold selection."""
from common48 import *

def main():
    ready()
    tables={}
    for name in ("order","remaining","interaction"):
        tables[name]=pd.read_csv(D/(name+".csv")).set_index(["clock","condition","method" if name=="order" else "control"])
    a=old.sample("original")
    b=old.sample("other")
    assert not set(a["g"][a["p"]<2])&set(b["g"])
    assert not set(a["g"][a["p"]<2])&set(a["g"][a["p"]==2])
    assert set(a["g"][a["p"]==2])==set(b["g"][b["p"]==2])
    assert np.diff(np.sort(np.r_[a["t"],b["t"]])).min()>=800
    rows=[]
    for tag,d in zip(tags,(a,b)):
        i=select(d,tag)
        hi=d["active"][i]
        g=d["g"][i]
        cases=[("first96",np.ones(len(g),bool),6),("active480",hi,30),("all480",np.ones(len(g),bool),30)]
        base=np.load(old.R/("base_"+tag+".npz"))
        Y=base["driver"][i]
        def rebuild(name):
            if name in base.files:orig=base[name][i]
            else:
                with np.load(old.R/("head_"+name+".npz")) as f:orig=Y-f[tag][i]
            if name in invariant:return np.stack([orig,orig])
            if name=="history":
                h=inputs(d,i).reshape(len(i),20,16,3).mean(2)
                coef=np.load(old.O/"param2.npz")["allfit_history"][:,:,59:89].reshape(3,30,10,3)
                diff=h[:,5:10].astype(float)-h[:,:5]
                shift=np.einsum("nwc,jtwc->ntj",diff,coef[:,:,:5]-coef[:,:,5:])
            else:
                raw=baseline(tag,name,i).astype(float)
                new,checks=get(tag,name,i)
                if name==pre:
                    q=np.load(old.O/"param0.npz")["allfit_parallel_pre"]
                elif name=="rand42":
                    q=np.load(old.O/"param1.npz")["allfit_parallel_rand"]
                else:q=np.load(old.R/("head_"+name+".npz"))["beta"]
                shift=sum((new[j]-raw[j])*q[:,:,46+j].T for j in (0,1))
            return np.stack([orig,orig-shift])
        data={}
        def store(name,r):
            e=(abs(r[:,:,:,0])/20+abs(r[:,:,:,1])/5+abs(r[:,:,:,2]))/3
            for cond,mask,h in cases:
                data[cond,name]=np.stack([e[:,mask&(g==u),:h].mean((1,2)) for u in sorted(set(g[mask]))],1)
        for name in (pre,*invariant,"history"):store(name,rebuild(name))
        for family in families:
            total=0.
            for s in seeds:
                key=family+str(s)
                pair=rebuild(key)
                total=total+pair
                store(key,pair)
            store(family+"_ensemble",total/3.)
            for cond,mask,h in cases:
                data[cond,family+"_mean"]=sum(data[cond,family+str(s)] for s in seeds)/3.
        base.close()
        for cond,mask,h in cases:
            n=len(set(g[mask]))
            take=np.random.default_rng(4601).integers(n,size=(5000,n))
            def check(table,key,x,y):
                ref=tables[table].loc[(tag,cond,key)]
                assert ref.windows==sum(mask) and ref.groups==n
                u=x-y
                c=np.percentile(u[take].mean(1),[2.5,97.5])
                vals=[u.mean()-ref.delta,c[0]-ref.lo,c[1]-ref.hi]
                assert (u<0).sum()==ref.lower
                if table!="interaction":
                    m1,m2=(ref.intact,ref.swapped) if table=="order" else (ref.pretrained,ref.alternative)
                    vals.extend([m1-x.mean(),m2-y.mean(),1-x.mean()/y.mean()-ref.reduction])
                assert np.max(np.abs(vals))<1.e-8,(table,key,vals)
                return np.max(np.abs(vals))
            errs=[]
            y=data[cond,pre]
            for key in (pre,*controls,*keys[1:]):
                x=data[cond,key]
                errs.append(check("order",key,*x))
                if key==pre:continue
                errs.append(check("remaining",key,y[1],x[1]))
                errs.append(check("interaction",key,y[0]-y[1],x[0]-x[1]))
            rows.append([tag,cond,sum(mask),n,len(errs),max(errs)])
        print("independent audit",tag,flush=True)
    write("audit",rows,"clock condition windows groups checks max_error")
if __name__=="__main__":main()
