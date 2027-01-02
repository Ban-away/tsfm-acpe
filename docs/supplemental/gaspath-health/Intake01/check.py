"""Reconstruct by endpoint order statistics, direct distance matrices, assignment and path recurrence."""
from pathlib import Path
import json
from itertools import combinations
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
assert __debug__
base=Path(__file__).resolve().parent
data=Path('runs/intake01')
u=np.load('runs/anchor01/starts.npz')
t,p,s,g=[u[k] for k in ('t','p','support','g')]
d=np.load(data/'acquired.npz')
w=d['load'];q=d['quiet']
tt=t[p==0];gg=g[p==0];eps=1.e-9
ix=np.searchsorted(tt,w[:,0])
assert len(set(ix))==8719 and np.array_equal(tt[ix],w[:,0])
saved=json.loads((data/'details.json').read_text())
a=json.loads((base/'closure.json').read_text())
caps=[];widths=[]
for group,row in zip(sorted(set(gg)),saved['segments']):
    h=w[gg[ix]==group];n=len(h)
    l=np.sort(h[:,1]);r=np.sort(h[:,3])
    # k intervals can share a point iff some i has left[i+k-1] <= right[i].
    cap=max(i for i in range(1,n+1) if np.any(l[i-1:]<=r[:n-i+1]+2*eps))
    need=(95*n+99)//100
    half=max(0.,.5*np.min(l[need-1:]-r[:n-need+1])-eps)
    assert abs(row['width95']-half)<1.e-10 and cap==row['const_max']
    widths.append(half);caps.append(cap/n)
assert abs(np.mean(caps)-a['fit']['const_max_eq'])<1.e-10
assert abs(np.median(widths)-a['fit']['width95_q'][1])<1.e-10
b=np.array([int((w[:,3]<-eps).sum()),int((w[:,1]>eps).sum())])
assert b.tolist()==[a['fit']['below'],a['fit']['above']]
assert a['fit']['contains']==len(w)-sum(b)
assert all(abs(w[:,2]-w[:,5]+w[:,4]+w[:,6])<1.e-9)
quiet={}
for k,side,i in saved['matched']:
    assert i not in quiet.values()
    quiet[k,side]=i
    z=tt[gg==k]
    gap=(q[i,0]-max(z)-800) if side else (min(z)-q[i,0]-300)
    assert gap>=0 and gap+300<=86400
assert len(quiet)==a['low_speed']['used']
def compare(pairs,stats,fields):
    minus,plus,overlap=0,0,0
    for x,y in pairs:
        centers=(x[1]+x[3]-y[1]-y[3])/2
        widths=(x[3]-x[1]+y[3]-y[1])/2+eps
        if abs(centers)<=widths:overlap+=1
        elif centers<0:minus+=1
        else:plus+=1
    assert [minus,plus,overlap]==[stats[f] for f in fields]
for side,label in enumerate(['before','after']):
    pairs=[(w[gg==k][(0,-1)[side]],q[i]) for (k,j),i in quiet.items() if side==j]
    compare(pairs,a['low_speed'][label],['load_lower','load_higher','overlap'])
both=[(q[quiet[k,1]],q[quiet[k,0]]) for k in set(gg) if (k,0) in quiet and (k,1) in quiet]
compare(both,a['low_speed']['after_vs_before'],['lower','higher','overlap'])
print('interval and quiet checks passed',len(widths),len(quiet))
edges=json.loads((data/'time_edges.json').read_text())
assert edges[0]==edges[1]
sets=[set(tuple(q) for q in e) for e in edges]
ids=sorted(set(g[p==2]),key=lambda k:t[g==k].min())
tol=[200,2,.5,100,100]
xx=np.empty((len(t),5))
for j,key in enumerate(['episodes','offset'],2):
    orig=np.load('runs/s46_codex/'+key+'.npz')
    pos=u['i'][p==j]
    assert np.array_equal(orig['t'][pos],t[p==j])
    load=orig['x'][pos,312:,0].astype(float)
    xx[p==j]=np.c_[orig['c'][pos],load.max(1)-load.min(1),load[:,-8:].sum(1)/8]
def feasible(x):
    if min(x.shape)<3 or x.sum()<3:return False
    i,j=linear_sum_assignment(x,maximize=True)
    return x[i,j].sum()>=3
def checkdays(h,m):
    # Each day can start at the first of its three matched keys in either clock.
    # Enumerate endpoints in reverse time order (last key).
    starts=[np.unique(np.concatenate([v[k][mat.any(axis=1-k)] for v,mat in zip(h,m)])) for k in [0,1]]
    def active(z,ts):return (z>=ts-85600)&(z<=ts)
    for a in starts[0][::-1]:
        data2=[]
        for (x,y),mat in zip(h,m):
            h0=active(x,a)
            if h0.sum()<3:break
            part=mat[h0];cols=part.any(0)
            if cols.sum()<3:break
            data2.append((y[cols],part[:,cols]))
        if len(data2)<2:continue
        for b in np.unique(np.concatenate([y for y,_ in data2]))[::-1]:
            if all(feasible(mat[:,active(y,b)]) for y,mat in data2):return True
    return False
for i,j in combinations(range(30),2):
    stop=max(t[g==ids[i]])+800;start=min(t[g==ids[j]])
    mats=[];times=[]
    for c in [2,3]:
        l=(p==c)&(g==ids[i])&s;r=(p==c)&(g==ids[j])&s
        u0,v0=t[l],t[r]
        x=cdist(xx[l]/tol,xx[r]/tol,metric='chebyshev')<=1.
        mats.append(x);times.append((u0,v0))
    inside=all(feasible(m[x>=stop-86400][:,y<=start+85600]) for (x,y),m in zip(times,mats))
    assert inside==((i,j) in sets[2])
    if not inside and (i,j) in sets[1]:
        assert checkdays(times,mats)
    if (i,j) not in sets[0]:
        possible=all(len(z)>=3 and np.any(z[2:]-z[:-2]<=85600) for pair in times for z in pair)
        if possible:assert any(not feasible(mat) for mat in mats)
cap=[0,0]
for j in range(1,30):
    cap.append(max(cap[-1],cap[-2]+int((j-1,j) in sets[2])))
assert cap[-1]==json.loads((base/'capacity.json').read_text())['adjacent']['disjoint']
print('435 pairs independently checked, adjacent maximum',cap[-1])
