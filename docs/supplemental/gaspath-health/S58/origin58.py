"""Audit only. Read pre-origin seconds from existing monthly files, no model evaluation."""
from common58 import *
from split45 import apply
def main():
    start()
    ids=[];data={};counts=[]
    for tag in tags:
        d=old.sample(tag)
        for label,idx in ([('fit',d['p']==0),('cal',d['p']==1)] if tag=='original' else [])+[(tag,d['p']>=2)]:
            data[label]={k:d[k][idx,:320] for k in ('x','driver')}
            data[label].update({k:d[k][idx] for k in ('t','c','folds')})
        del d
    names=list(data)
    stack=lambda k:np.concatenate([data[m][k] for m in names])
    start_sec=stack('t')
    assert np.diff(np.sort(start_sec)).min()>=900
    ix=np.cumsum([0]+[len(data[m]['t']) for m in names])
    xx,cc,v,fold=map(stack,('x','c','driver','folds'))
    del data
    gap=np.zeros((len(cc),3))
    seen=np.zeros(len(cc),int)
    tail=None
    for f in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
        a=np.load(f,mmap_mode='r')
        ii=np.flatnonzero((start_sec+319>=a[0,0])&(start_sec+319<=a[-1,0]))
        if len(ii):
            t=a[:,0].astype(int)
            for batch in range(0,len(ii),128):
                j=ii[batch:batch+128]
                jj=start_sec[j,None]+np.arange(320)
                jj0=jj<t[0]
                z=a[np.minimum(np.searchsorted(t,jj),len(t)-1)]
                if jj0.any():
                    assert tail is not None
                    z[jj0]=tail[np.searchsorted(tail[:,0],jj[jj0])]
                assert np.array_equal(z[:,:,0],jj)
                temp=z[:,:,7:9].mean(2)
                u=np.stack([z[:,:,2],z[:,:,5]/np.sqrt((temp+273.15)/288.15),z[:,:,6]*1000,z[:,:,-8:].mean(2)],2)
                c=np.stack([z[:,312:,2].mean(1),temp[:,312:].mean(1),z[:,312:,9].mean(1)],1)
                x=(u-u[:,312:].mean(1,keepdims=True)).astype('f')
                gap[j,0]=abs(cc[j]-c).max(1)
                gap[j,1]=abs(xx[j]-x).max((1,2))
                seen[j]+=1
        tail=np.array(a[-320:])
    assert (seen==1).all() and gap[:,:2].max()<1.e-7
    with np.load('runs/s45_codex/path.npz') as f:
        for k in range(5):
            j=np.flatnonzero(fold==k)
            for a in range(0,len(j),192):
                b=j[a:a+192]
                vv=apply(dict(x=xx,c=cc),b,f['K'][k],f['B'][k])
                gap[b,2]=abs(vv-v[b]).max((1,2))
    assert gap[:,2].max()<.001
    for k,m in enumerate(names):
        b=slice(ix[k],ix[k+1])
        counts.append([m,len(seen[b]),int(seen[b].min()),int(seen[b].max()),*gap[b].max(0)])
    table('origin',counts,'phase windows min_seen max_seen initial_error series_error driver_error')
    print(counts)
if __name__=='__main__':main()
