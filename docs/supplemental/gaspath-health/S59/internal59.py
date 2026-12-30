"""One worker per clock. GPU difference path vs CPU full S54 regression."""
from common59 import *
import torch
def dev(x):return torch.as_tensor(x,dtype=torch.float64,device='cuda')
def events(z,b):
    b=dev(b[:4])
    F=(z.abs()/b[:3]>b[3]).any(1)
    x=[F[:,None].double()]
    for m in (1.,481/960):
        c=sum(.5*((sgn*z+dev(amp)*m)/b[:3]>b[3]).double() for sgn in (-1,1))
        x.append(c*(~F[:,None]))
    return torch.cat(x,1)
def pack(x,mask,m):
    return torch.stack([x[m&(mask==i)].mean(0) for i in torch.unique(mask[m],sorted=True)]).cpu().numpy()
def sig():return old.sig(out/'internal59.py',work/'cuts.npz',out/'common59.py')
@torch.inference_mode()
def worker(card):
    assert torch.cuda.device_count()==1
    tag=tags[card]
    dest=work/(tag+'.npz')
    src=start();Dcut=q.sealed();Fcut=sealed()
    if dest.exists():
        with np.load(dest) as f:assert str(f['src'])==sig()
        print('VERIFIED CACHE',tag);return
    print('GPU',card,torch.cuda.get_device_name(0),tag,flush=True)
    i,a,y,(g,p,act),err=q.data(tag)
    raw=old.sample(tag)
    u=raw['x'][i,792:,0].mean(1)
    assert np.array_equal(g,raw['g'][i])
    del raw
    long=p==2
    masks=[long,long&act,long,long&(u>=60),long&(u<=-60),~long]
    gd=dev(g);md=[dev(x).bool() for x in masks]
    res={};total={};W=dev(amp)
    checks=np.zeros(5)
    def collect(m,x,flat,per):
        d=dev(x)
        assert tuple(d.shape)==(len(i),30,3)
        v=d+per.sum(0)
        checks[0]=max(checks[0],abs(v.cpu().numpy()-flat).max())
        z0=d.mean(1);z1=v.mean(1)
        check0=events(z0,Dcut[m]);check1=events(z1,Fcut.get(m,Dcut[m]));fixed=events(z1,Dcut[m])
        for h,b,ref in [(x,Dcut[m],check0),(flat,Fcut.get(m,Dcut[m]),check1),(flat,Dcut[m],fixed)]:
            j=q.mark(h,b)[:,:7]
            assert np.array_equal(ref.cpu().numpy(),j)
        for k,mask in zip(conds,md):
            stop=6 if k=='first96' else 30
            def ab(t):return torch.cat([t,(t/W).mean(1,keepdim=True)],1)
            summaries=[ab(t[:,:stop].abs().mean(1)) for t in (d,v)]
            # Signed-mean and monitor columns used only for all480 and active480.
            if k in ('all480','active480'):
                cov=per.mean(2)
                summaries.extend([ab(z0.abs()),ab(z1.abs()),check0,check1,fixed,
                                  cov[0].abs(),cov[1].abs(),(z0-z1).abs()])
                assert ((z1-z0)-cov.sum(0)).abs().max()<1e-8
            A=torch.cat(summaries,1)
            r=pack(A,gd,mask)
            cpu=old.by(A[mask].cpu().numpy(),g[mask.cpu().numpy()])
            checks[1]=max(checks[1],abs(cpu-r).max())
            res[k+'_'+m]=r
    with np.load(R/(tag+'.npz')) as archive:
        assert str(archive['src'])==q.sig()
        for k,v in zip(('i','g','phase','active'),(i,g,p,act)):assert np.array_equal(archive[k],v)
        for m,r in q.predictions(tag,src,i,a,y):
            checks[2]=max(checks[2],abs(archive[m]-r.mean(1)).max())
            if m in keys:
                v=s.fixed_net(tag,i,m).astype(float)
                beta=s.readfit(m)['beta']
                Z=dev(v);P=dev(beta[:,:,-2:].transpose(2,1,0).copy())[:,None]
                U=Z-Z.mean(2,keepdim=True)
                per=U*P
                checks[3]=max(checks[3],float(U.mean(2).abs().max()))
                cov=U*(P-P.mean(2,keepdim=True))
                checks[4]=max(checks[4],float((per.mean(2)-cov.mean(2)).abs().max()))
                alt=np.broadcast_to(v.mean(2,keepdims=True),v.shape)
                flat=y-s.apply(a,alt,m,beta)
                if m!=pre:
                    fam=m.rstrip("0123456789")
                    assert fam in families
                    if fam not in total:total[fam]=[0.,0.]
                    total[fam][0]=total[fam][0]+flat/3
                    total[fam][1]=total[fam][1]+per/3
            elif m in ens:
                flat,per=total.pop(m.split('_')[0])
            else:
                flat=r
                per=dev(np.zeros((2,1,30,3))).expand(2,len(i),30,3)
            collect(m,r,flat,per)
            print('checked',m,flush=True)
    assert not total
    for k,mask in zip(conds,masks):
        for f in families:
            res[k+'_'+f+'_mean']=np.mean([res[k+'_'+f+str(t)] for t in seeds],axis=0)
        res[k+'_n']=np.array([mask.sum(),len(set(g[mask]))])
    assert max(checks)<1e-7
    s.save(dest,src=sig(),card=card,checks=checks,power=err,**res)
    print(tag,'DONE',checks,flush=True)
if __name__=='__main__':worker(int(sys.argv[2]))
