"""Train each affine head only on its own fold-held-out encoder outputs."""
from common51 import *
from fit46 import blockcols,solve
from score48 import estimate,coefficient

def train(a,net):
    y=a['y'];g=a['g'];mask=np.ones(len(g),bool)
    beta=[];pred=np.empty_like(y)
    for j,limit in enumerate((3.,1.,.15)):
        A,X=blockcols(a['a'],None,a['z'],a['v'],j,None,'common')
        X=np.concatenate([X,net[:,:,:,j].transpose(1,2,0)],2)
        assert A.shape==(8719,38) and X.shape==(8719,30,9)
        pred[:,:,j],b=solve(A,X,y[:,:,j],g,mask,limit)
        beta.append(b)
    return np.stack(beta),pred

def apply(a,net,beta):
    return estimate(a['a'],None,a['z'],a['v'],net,beta)

def main():
    lk=lock('fit')
    ready()
    a=fit_data()
    r=[];forward=[]
    assert all(foldpath(k,m).exists() for k in range(4) for m in changed)
    for m in changed:
        seen=np.zeros(8719,int)
        nets=np.empty((2,2,8719,30,3),np.float32)
        for k in range(4):
            te,out,checks=read_fold(k,m,a)
            assert checks[6]<1e-7 and checks[7]<1e-5 and max(checks[8:])<.003
            assert int(checks[0])+len(te)==8719 and int(checks[1])==len(te)
            seen[te]+=1
            for side in range(2):
                nets[side][:,te]=out[side]
            forward.append([m,k,*checks])
        assert np.all(seen==1) and np.isfinite(nets).all()
        dest=R/('beta_'+m+'.npz')
        if not dest.exists():
            # Replay the old grouped design to ensure that rows and scaling match S46/S47.
            ref=baseline('original',m,a['fit'])
            q=coefficient(m)
            if m in (pre,'rand42'):
                key='allfit_parallel_'+('pre' if m==pre else 'rand')
                prior=np.load(old.O/('read'+str(int(m!=pre))+'.npz'))[key][a['fit']]
            else:
                prior=np.load(old.R/('head_'+m+'.npz'))['original'][a['fit']]
            replay=abs(prior-apply(a,ref,q)).max()
            assert replay<1e-7,(m,replay)
            checks=[replay]
            coef=[]
            for features in nets:
                b,pred=train(a,features)
                err=abs(pred-apply(a,features,b)).max()
                assert err<1e-7 and np.isfinite(b).all()
                checks.append(err)
                coef.append(b)
            save(dest,beta=np.stack(coef),source=coef_sig(m),key=m,checks=checks)
        b,s=coefs(m)
        r.append([m,len(seen),len(set(a['g'])),seen.min(),seen.max(),b.shape[-1]-1,*s])
        print('frozen',m,s,flush=True)
    write('forward',forward,'model fold source_windows target_windows source_groups target_groups heads probes weighting_error row_error native_error product_error batch_error')
    write('fit',r,'model windows segments min_uses max_uses columns prior_error T_error F_error')
    code=old.sig(*(R/('beta_'+m+'.npz') for m in changed))
    if not (R/'frozen.npz').exists():save(R/'frozen.npz',code=code)
    assert code==str(np.load(R/'frozen.npz')['code'])
    print('ALL_FROZEN',flush=True)
if __name__=='__main__':main()
