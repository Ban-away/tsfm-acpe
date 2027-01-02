"""Predefined matching. Receives only the masked 5-block summaries."""
from scan import R,D,windows,stamp,save,sig,lock
import numpy as np, networkx as nx, csv,json
LABELS=['same_sign_time','load','intake','pt','initial','vane','A','same_stroke','diff_speed','B']
BASE=['grid','continuous','loaded','environment','quiet','straight','excited','separated']
EPS=1e-8
def select(t,b,mad):
    d=b[:,-1]-b[:,0]
    speed=(np.abs(d[:,2:4])>=np.maximum(20.,5*mad)-EPS).all(1)
    keep=speed & (d[:,2]*d[:,3]>0)&(np.abs(d[:,2:4])<=b[:,0,2:4]*.02+EPS).all(1)
    a=np.flatnonzero(keep)
    order=a[np.lexsort((t[a],-np.round(abs(d[a,0]),8)))]
    selected=np.zeros(len(t),bool)
    marked=selected.copy()
    for j in order:
        if marked[j]:continue
        selected[j]=True
        marked[np.abs(t-t[j])<160]=True
    return a,np.flatnonzero(selected)
def graph(t,b,scale):
    d=b[:,-1]-b[:,0]
    # left and right indices refer to distinct, chronologically ordered events
    edges=[];ct=np.zeros(10,dtype=int)
    for h in range(0,len(t),128):
        left=np.arange(h,min(len(t),h+128))
        dt=t[None,:]-t[left,None]
        a,c=np.where((dt>=160)&(dt<=86400)&(d[left,None,0]*d[None,:,0]>0)&(d[left,None,3]*d[None,:,3]>0))
        a=left[a];ct[0]+=len(a)
        if not len(a):continue
        pr=np.log(abs(d[a,0]/d[c,0]))/np.log(1.25)
        keep=(np.abs(pr)<=1+EPS)&(abs(b[a,0,0]-b[c,0,0])<=25+EPS)&(abs(b[a,-1,0]-b[c,-1,0])<=25+EPS)
        ct[1]+=int(keep.sum())
        if not keep.any():continue
        a,c,pr=a[keep],c[keep],pr[keep]
        x=b[c]-b[a];delta=d[c]-d[a]
        A=x[:,[0,-1],4:6]/[.5,.3]
        L=x[:,:,6]/20
        U=x[:,0,2:4]/20
        V=x[:,:,1]/.2
        keep=(abs(A)<=1+EPS).all((1,2));ct[2]+=int(keep.sum())
        keep&=(abs(L)<=1+EPS).all(1);ct[3]+=int(keep.sum())
        keep&=(abs(U)<=1+EPS).all(1);ct[4]+=int(keep.sum())
        keep&=(abs(V)<=1+EPS).all(1);ct[5]+=int(keep.sum())
        if not keep.any():continue
        cost=((t[c]-t[a])/86400)**2+pr**2+((x[:,[0,-1],0]/25)**2).sum(1)+(A**2).sum((1,2))+(L**2).sum(1)+(U**2).sum(1)+(V**2).sum(1)
        gap=delta[:,2:4]
        ratio=abs(d[a,2:4]/d[c,2:4])
        repeat=(abs(gap)<=10+EPS).all(1)&(np.maximum(ratio,1/ratio)<=1.25+EPS).all(1)
        match=abs(delta[:,1])<=.05+EPS
        split=(abs(gap)>=np.maximum(15.,3*np.sqrt(2)*scale)-EPS).all(1)&(gap.prod(1)>0)
        tests=np.column_stack([repeat,match,split,match&split])
        ct[6:]+=tests[keep].sum(0)
        edges.append(np.c_[a,c,cost,tests,abs(gap),abs(delta[:,1])][keep])
    return np.concatenate(edges) if edges else np.empty((0,10)),ct
def assign(e,col):
    sub=e if col==2 else e[e[:,col]==1]
    graph=nx.Graph()
    for i,j,c in sub[:,:3]:graph.add_edge(int(i),int(j),w=-round(c*1e9))
    picked=nx.max_weight_matching(graph,maxcardinality=True,weight='w')
    return np.array(sorted(tuple(sorted(z)) for z in picked),np.int64).reshape(-1,2)
def table(rows,title):
    with (D/(title+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def capacity(t,e):
    # At most one end point in any period shorter than 160 s.
    if not len(e):return 0
    s=np.unique(t[e[:,:2].astype(int)])
    j=0;cnt=0
    while j<len(s):
        j=np.searchsorted(s,s[j]+160);cnt+=1
    return min(len(e),cnt//2)
def main():
    guard=lock('pair')
    assert not (R/'sealed.npz').exists()
    records=list(windows())
    raw=[];quality=[];dist=[]
    for i,k,_,_ in records:
        v=np.load(R/f'segment{i}.npz')
        assert str(v['source'])==stamp() and k==int(v['fold'])
        raw.append((v['t'],v['b'],v['count']))
        q=v['quiet']
        quality.append((k,len(q)))
        dist.append(1.4826*np.median(abs(q-np.median(q,axis=0)),axis=0))
    scales=[]
    for k in range(4):
        refs=[q for (f,n),q in zip(quality,dist) if f!=k and n>=30]
        assert len(refs)>=8
        scales.append(np.median(refs,axis=0))
    detail=[];secret={};figures=[]
    for label in ('primary','all_starts'):
        count=[];splits=[];same=[];loose=[]
        for (i,k,_,_),(t,b,ct) in zip(records,raw):
            idx=select(t,b,scales[k])
            ix=idx[1] if label=='primary' else idx[0]
            e,c=graph(t[ix],b[ix],scales[k])
            line=dict(zip(BASE,ct.tolist()+[len(idx[0]),len(idx[1])]))
            line.update(zip(LABELS,c.tolist()))
            for j,x in enumerate(['common','A','same_stroke','diff_speed','B'],2):
                if label=='primary':
                    used=assign(e,j)
                    line['pairs_'+x]=len(used)
                    secret[f's{ i }_'+x]=t[ix[used]]
                    if x in ('A','B'):secret[f'blocks{ i }_'+x]=b[ix[used]]
                else:
                    sub=e if j==2 else e[e[:,j]==1]
                    line['bound_'+x]=capacity(t[ix],sub)
            secret[f'{label}_nodes_{i}']=t[ix]
            secret[f'{label}_edges_{i}']=e
            same.extend(e[e[:,4]==1,8]);splits.extend(e[e[:,5]==1,9]);loose.extend(e[:,8])
            count.append(line)
        if label=='primary':
            gates={}
            for key in ('A','B'):
                v=np.array([row['pairs_'+key] for row in count])
                gates[key]=bool(v.sum()>=30 and (v>0).sum()>=12 and v.max()*3<=v.sum())
            if all(gates.values()):failure=False
            else:failure=True
        for name in count[0]:
            vals=np.array([row[name] for row in count])
            detail.append(dict(pool=label,stage=name,total=int(vals.sum()),segments=int((vals>0).sum()),largest=int(vals.max())))
        for key,y in [('common_speed_gap',loose),('same_stroke_speed_gap',same),('diff_speed_vane_gap',splits)]:
            vals=np.percentile(y,[0,25,50,75,95,100]).tolist() if len(y) else [None]*6
            figures.append(dict(pool=label,measure=key,n=len(y),**dict(zip(['min','p25','median','p75','p95','max'],vals))))
        if not failure:break
    save(R/'sealed.npz',**secret,scales=scales,source=sig(D/'protocol.md',D/'scan.py',D/'pair.py'),passed=not failure)
    table(detail,'counts');table(figures,'gaps')
    meta=dict(folds_scale_Ng_Nc=np.asarray(scales).tolist(),quiet_segments=len([1 for f,n in quality if n>=30]),
        pass_criteria=gates,pressure_release=not failure,segments=len(records))
    (D/'decision.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)
if __name__=='__main__':main()
