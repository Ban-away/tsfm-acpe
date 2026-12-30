"""Magnitude audit on the two pre-specified strong dynamic subsets, no model runs."""
from seal57 import *
def main():
    assert (work/'VERIFIED').is_file()
    start()
    oldcut=q.sealed()[pre]
    newcut=load()['I_'+pre]
    rows=[]
    for tag in tags:
        d=old.sample(tag)
        i=s.select(d,tag)
        with np.load(R/(tag+'.npz')) as f:
            assert str(f['src'])==q.sig() and np.array_equal(i,f['i'])
            w=(f['phase']==2)&f['active']
            g=f['g'][w]
            z=f[pre][w]
        assert w.sum()==(533 if tag=='original' else 504)
        a=d['driver'][i[w],:320].astype(float).reshape(-1,20,16,3).mean(2)/amp
        t=np.arange(20)-9.5
        c=a-a.mean(1,keepdims=True)-t[None,:,None]*(a*t[None,:,None]).sum(1,keepdims=True)/(t@t)
        r2=(c*c).mean(1)
        strength=r2/(1.+r2)
        base=s.fixed_net(tag,i,pre)
        v=read(tag,pre,i)[0]
        dy=delta(tag,pre,i,base)[:,w]
        def marks(x,b):
            off=np.repeat(x[:,None],30,axis=1)
            return q.mark(off,b)[:,:7]
        prior=marks(z,oldcut)
        def flips(b):return int(np.any(prior!=marks(z-dy[0].mean(1),b),axis=1).sum())
        # Report raw window counts and segment-weighted mean magnitudes separately.
        f0,f1=flips(oldcut),flips(newcut)
        mat=np.stack([np.sqrt(r2),strength,abs(v[0,w].astype(float)-base[0,w]).mean(1),
                      abs(dy[0]).mean(1),abs(dy[0].mean(1)),abs(dy[0]-dy[1]).mean(1)],axis=-1)
        for j,k in enumerate('NPT'):
            rows.append([tag,k,len(g),len(np.unique(g)),int((r2[:,j]<1).sum()),*old.by(mat[:,j],g).mean(0),f0,f1])
    table('magnitude',rows,'clock channel windows groups below_one rms ridge_ratio fine_abs final_abs signed_mean_abs placements_abs any_flip_fixed any_flip_own')
if __name__=='__main__':main()
