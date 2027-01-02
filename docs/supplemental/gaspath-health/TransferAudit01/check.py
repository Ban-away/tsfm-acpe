"""Independent check using all terms of S54's design and endpoint geometry."""
from pathlib import Path
import csv
import numpy as np
import common54 as s
assert __debug__
root=Path(__file__).resolve().parent
seal=np.load('runs/s55_codex/sealed.npz')
def threshold(key):
    b=seal['bounds'][list(seal['method']).index(key)]
    return b[:3]*b[3]
def read(file,tag,scope):
    with (root/(file+'.csv')).open() as f:
        return {r['channel']:r for r in csv.DictReader(f) if r['clock']==tag and r['scope']==scope}
def weights(g):
    groups,idx,n=np.unique(g,return_counts=True,return_inverse=True)
    return 1/(len(groups)*n[idx])
def values(z,m,w):
    u=w@z[m].mean(1)
    return [*u,np.mean(u/s.old.amp)]
err=[]
def compare(x,y):
    err.append(abs(float(x)-float(y)))
    assert err[-1]<1.e-8 and np.isfinite(err[-1]),err[-1]
def run(tag):
    d=s.old.sample(tag)
    ix=s.select(d,tag)
    sel=d['p'][ix]==2
    g=d['g'][ix][sel]; act=d['active'][ix][sel]
    data=s.eval_data(d,ix)
    a=np.load('runs/s55_codex/'+tag+'.npz')
    def predict(key,z):
        return s.apply(data,z,key,s.readfit(key)['beta'])[sel]
    y=data['y'][sel]
    net=s.fixed_net(tag,ix,s.pre).copy()
    A=y-predict(s.pre,net)
    B=y-np.mean([predict('tcn'+str(k),s.fixed_net(tag,ix,'tcn'+str(k))) for k in s.seeds],axis=0)
    for x,name in [(A,s.pre),(B,'tcn_ensemble')]:
        compare(abs(x-a['blocks_'+name][sel]).max(),0)
    uv=np.load('runs/s63_codex/'+tag+'_parallel_pre.npz')['y']
    res=[]
    for v in uv:
        z=net.astype(float)
        z[0,sel]=v
        res.append(y-predict(s.pre,z))
    e,f=res
    for key,m,stop in [('first96',np.ones(len(g),bool),6),('active480',act,30)]:
        w=weights(g[m]);parts=read('structure',tag,key)
        maxstep=abs(e-f)
        # Closest point to zero on the feasible interval of residuals.
        ideal=np.clip(0,e-maxstep,e+maxstep)
        gain=abs(e)-abs(f)
        for label,val in [('cap',abs(e)-abs(ideal)),('gain',gain),('benefit',gain.clip(min=0)),
                          ('harm',(-gain).clip(min=0)),('O',abs(e)),('I',abs(f)),('step',maxstep)]:
            for name,x in zip(s.channels,values(val[:,:stop],m,w)):compare(x,parts[name][label])
    aa=threshold(s.pre);bb=threshold('tcn_ensemble')
    # Distances of a rectangular box to zero, in units of three different limits.
    a0,b0=A.sum(1),B.sum(1)
    for key,m in [('all',np.ones(len(g),bool)),('active',act)]:
        w=weights(g[m]);tab=read('decision',tag,key);t=read('loss',tag,key)
        for name,q in [('A',A),('B',B)]:
            for label,val in [('J',abs(q.sum(1,keepdims=True))/30),('L',abs(q))]:
                for ch,x in zip(s.channels,values(val,m,w)):compare(x,t[ch][label+'_'+name])
        for j,ch in enumerate(s.channels):
            cols=[j] if j<3 else [0,1,2]
            b_yes=np.max((abs(b0)/(30*bb))[:,cols],axis=1)>1
            a_yes=np.max((abs(a0)/(30*aa))[:,cols],axis=1)>1
            compare((b_yes[m]^a_yes[m]).sum(),tab[ch]['differ'])
            for label,width in [('small',abs(b0-a0)),('large',abs(B-A).sum(1))]:
                low,high=(b0-width)/(30*aa),(b0+width)/(30*aa)
                near=np.max(abs(np.clip(0,low,high))[:,cols],1)
                far=np.max(np.maximum(abs(low),abs(high))[:,cols],1)
                unlocked=np.where(b_yes,near<=1,far>1)
                compare(unlocked[m].sum(),tab[ch][label+'_open'])
                compare(100*(w@unlocked[m]),tab[ch][label+'_open_pct'])
s.frozen(True)
for tag in ['original','other']:run(tag)
print('checks',len(err),'max_abs_error',max(err))
