"""Use the frozen readout on the S49 native T and the S50 fixed-time F."""
from common50 import *
from fit46 import pieces
from score48 import coefficient,estimate,pair,delta_ci

def evaluate(tag,tables):
    d=old.sample(tag)
    i=select(d,tag)
    g=d["g"][i]
    late=d["p"][i]==2
    net=d["x"][i,792:,0].mean(1)
    cases=[("first96",late,6),
           ("active480",late&d["active"][i],30),
           ("all480",late,30),
           ("up480",late&(net>=60),30),
           ("down480",late&(net<=-60),30),
           ("short480",~late,30)]
    a,_,z,v,y=[x[i] for x in pieces(d)]
    for arr in (a,z,v):arr.setflags(write=False)
    base=np.load(old.R/("base_"+tag+".npz"))
    assert np.max(abs(y-base["driver"][i]))<1e-8
    stats={}
    def arm(name):
        if name in base.files:orig=base[name][i]
        else:
            with np.load(old.R/("head_"+name+".npz")) as h:orig=y-h[tag][i]
        if name not in changed:return np.stack([orig,orig])
        G=baseline(tag,name,i)
        T,_=prev.get(tag,name,i)
        F,checks=get(tag,name,i)
        q=coefficient(name)
        dynamic=estimate(a,None,z,v,T,q)
        fixed=estimate(a,None,z,v,F,q)
        def shift(values):
            return ((values.astype(float)-G)*q[:,:,-2:].transpose(2,1,0)[:,None]).sum(0)
        err=np.max(abs(y-dynamic-(orig-shift(T))))
        bias=np.max(abs(y-fixed-(orig-shift(F))))
        assert max(err,bias)<1.e-7,(name,err,bias)
        tables["forward"].append([tag,name,len(i),*checks,err,bias])
        if name==pre:
            # Both raw heads predict the same uncalibrated continuation target. No new selection.
            for k,path in enumerate(("fine","coarse")):
                capture(path,np.stack([y-T[k],y-F[k]]),True)
        return np.stack([y-dynamic,y-fixed])
    def capture(key,r,diagnostic=False):
        assert np.isfinite(r).all()
        for c,mask,b,*_ in cases:
            point=(np.abs(r[:,mask,:b,:])/old.amp).mean(2)
            s=old.by(point.transpose(1,0,2),g[mask])  # segments x arms x channels
            avg=s.mean(2)
            if not diagnostic:stats[key,c]=avg
            if diagnostic or key==pre:
                label=key if diagnostic else "readout"
                for j,channel in enumerate(("speed","pressure","temp","joint")):
                    unit=s[:,:,j] if j<3 else avg
                    tables["path"].append([tag,c,label,channel,mask.sum(),len(s),*pair(*unit.T)])
    for key in (pre,"common","history","last","tail"):capture(key,arm(key))
    for f in families:
        total=0.
        for seed in seeds:
            key=f+str(seed)
            r=arm(key)
            capture(key,r)
            total=total+r/3.
        capture(f+"_ensemble",total)
        for c,*_ in cases:stats[f+"_mean",c]=np.mean([stats[f+str(s),c] for s in seeds],axis=0)
    base.close()
    ref=pd.read_csv(prev.D/"isolated.csv",float_precision="round_trip")
    for c,mask,b in cases:
        prior=ref[(ref.clock==tag)&(ref.condition==c)].set_index("control",verify_integrity=True)
        y0=stats[pre,c]
        idcols=[tag,c,int(mask.sum()),len(y0)]
        tables["time"].append([*idcols,pre,*pair(*y0.T)])
        diffs=[]
        for key in controls+keys[1:]:
            x=stats[key,c]
            left=pair(y0[:,0],x[:,0])
            right=pair(y0[:,1],x[:,1])
            vals=prior.loc[key,["pretrained","baseline","reduction","delta","lo","hi","lower"]]
            assert len(x)==prior.loc[key,"groups"] and mask.sum()==prior.loc[key,"windows"]
            diffs.append(max(abs(vals.to_numpy(float)-left)))
            tables["dynamic"].append([*idcols,key,*left])
            tables["fixed"].append([*idcols,key,*right])
            if key.startswith("rand"):
                tables["time"].append([*idcols,key,*pair(*x.T)])
                tables["interaction"].append([*idcols,key,*delta_ci(y0[:,0]-y0[:,1],x[:,0]-x[:,1])])
            else:assert np.array_equal(x[:,0],x[:,1])
        assert max(diffs)<1e-8,(tag,c,max(diffs))
        tables["reference"].append([*idcols,len(diffs),max(diffs)])
    print("S49 replay OK",tag,flush=True)

def main():
    ready()
    ids="clock condition windows groups "
    diff="delta lo hi lower"
    vs=ids+"control pretrained baseline reduction "+diff
    cols={"time":ids+"method T F reduction "+diff,"interaction":ids+"control "+diff,
          "path":"clock condition path channel windows groups T F reduction "+diff,
          "dynamic":vs,"fixed":vs,"reference":ids+"checks max_error",
          "forward":"clock model windows probes native_error replay_error product_error batch_error dynamic_error fixed_error"}
    rows={k:[] for k in cols}
    a,b=(old.sample(tag) for tag in tags)
    fit=check_partition(a,b)
    info=[]
    for name in changed:
        u,v,s=check_bank(name,fit,a["g"][fit])
        assert u.shape[2]==v.shape[2]==int(s[2])
        assert int(s[0])==8719 and int(s[1])==27 and s[3]<1e-7 and s[4]<1e-5
        assert max(abs(x.sum(-1,dtype="d")-1).max() for x in (u,v))<1e-5
        info.append([name,*s])
    write("fit",info,"model fit_windows segments heads weighting_error sum_error")
    del a,b
    for tag in tags:evaluate(tag,rows)
    for k in cols:write(k,rows[k],cols[k])

if __name__=="__main__":main()
