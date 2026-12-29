"""Reconstruct T and F independently by shifting archived G residuals, and index operating segments directly."""
from common50 import *

def main():
    ready()
    a,b=(old.sample(t) for t in tags)
    assert set(a["g"][a["p"]==2])==set(b["g"][b["p"]==2])
    assert not set(a["g"][a["p"]<2])&set(b["g"])
    assert np.diff(np.sort(np.r_[a["t"],b["t"]])).min()>=800
    assert a["t"][a["p"]<2].max()+800<=min(a["t"][a["p"]>=2].min(),b["t"].min())
    def read(key):
        cols=["clock","condition"]+(["path","channel"] if key=="path" else ["method" if key=="time" else "control"])
        return pd.read_csv(D/(key+".csv"),float_precision="round_trip").set_index(cols,verify_integrity=True)
    got={key:read(key) for key in ("time","interaction","dynamic","fixed","path")}
    out=[]
    for tag,d in zip(tags,(a,b)):
        idx=np.where((d["p"]==2)|(d["p"]==3))[0]
        g=d["g"][idx]
        late=d["p"][idx]==2
        power=d["x"][idx,:,0]
        active=np.ptp(power[:,312:].astype(float),axis=1)>d["cut"]
        change=power[:,-8:].mean(1)
        use={"first96":late,"all480":late,"active480":late&active,"short480":~late,
             "up480":late&(change>=60),"down480":late&(change<=-60)}
        base=np.load(old.R/("base_"+tag+".npz"))
        y=base["driver"][idx]
        data={}
        def collect(key,r):
            scaled=np.abs(r)/np.array([20.,5.,1.])
            for c,mask in use.items():
                stop=6 if c=="first96" else 30
                part=np.stack([scaled[:,mask&(g==k),:stop,:].mean((1,2)) for k in sorted(set(g[mask]))])
                data[key,c]=np.concatenate([part,part.mean(2,keepdims=True)],2)
        def errors(key):
            if key in base.files:cache=base[key][idx]
            else:
                with np.load(old.R/("head_"+key+".npz")) as m:cache=y-m[tag][idx]
            if key not in changed:return np.stack([cache,cache])
            if key==pre:bet=np.load(old.O/"param0.npz")["allfit_parallel_pre"]
            elif key=="rand42":bet=np.load(old.O/"param1.npz")["allfit_parallel_rand"]
            else:bet=np.load(old.R/("head_"+key+".npz"))["beta"]
            grouped=baseline(tag,key,idx).astype(float)
            dynamic=prev.get(tag,key,idx)[0].astype(float)
            fixed=get(tag,key,idx)[0].astype(float)
            def reconstruct(x):
                return cache-(x[0]-grouped[0])*bet[:,:,46].T-(x[1]-grouped[1])*bet[:,:,47].T
            if key==pre:
                for j,branch in enumerate(("fine","coarse")):
                    collect(branch,np.stack([y-dynamic[j],y-fixed[j]]))
            return np.stack([reconstruct(dynamic),reconstruct(fixed)])
        for key in (pre,"history","common","last","tail"):collect(key,errors(key))
        for f in families:
            avg=0.
            for s in seeds:
                k=f+str(s)
                v=errors(k)
                avg=avg+v
                collect(k,v)
            collect(f+"_ensemble",avg/3.)
            for c in use:data[f+"_mean",c]=sum(data[f+str(s),c] for s in seeds)/3.
        base.close()
        for c,mask in use.items():
            n=len(set(g[mask]))
            ix=np.random.default_rng(4601).integers(n,size=(5000,n))
            diffs=[]
            def check(key,labels,x,y):
                ref=got[key].loc[(tag,c,*labels)]
                assert int(ref.windows)==sum(mask) and int(ref.groups)==n
                v=x-y
                assert (v<0).sum()==ref.lower,(key,labels,c)
                lo,hi=np.percentile(v[ix].mean(1),[2.5,97.5])
                diffs.extend([lo-ref.lo,hi-ref.hi,v.mean()-ref.delta])
                if key!="interaction":
                    l,r=(ref["T"],ref["F"]) if key in ("time","path") else (ref.pretrained,ref.baseline)
                    diffs.extend([x.mean()-l,y.mean()-r,1-x.mean()/y.mean()-ref.reduction])
            T,F=data[pre,c][:,:,3].T
            check("time",[pre],T,F)
            for key in (*controls,*keys[1:]):
                q,r=data[key,c][:,:,3].T
                check("dynamic",[key],T,q)
                check("fixed",[key],F,r)
                if key.startswith("rand"):
                    check("time",[key],q,r)
                    check("interaction",[key],T-F,q-r)
            for k in ("fine","coarse","readout"):
                for j,ch in enumerate(("speed","pressure","temp","joint")):
                    check("path",[k,ch],*data[pre if k=="readout" else k,c][:,:,j].T)
            assert len(diffs)==351 and max(abs(np.asarray(diffs)))<1e-8,(tag,c,len(diffs))
            out.append([tag,c,sum(mask),n,61,max(abs(np.asarray(diffs)))])
        print("independent check OK",tag,flush=True)
    assert sum(len(x) for x in got.values())==sum(t[4] for t in out)
    write("audit",out,"clock condition windows groups checks max_error")

if __name__=="__main__":main()
