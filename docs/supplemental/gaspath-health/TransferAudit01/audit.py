"""One retrospective transfer audit. No trained code, no mutable data, no individual records exported."""
from pathlib import Path
import hashlib, csv
import numpy as np

assert __debug__
here = Path(__file__).resolve().parent
runs = Path("runs")
docs = Path("reports")
A, B = "parallel_pre", "tcn_ensemble"
s54, s55, s63 = [runs/f"s{n}_codex" for n in [54,55,63]]
r54, r55, r63 = [docs/f"s{n}_codex" for n in [54,55,63]]
amp = np.array([20.,5.,1.])
channels = ["speed","pressure","temp","joint"]
def sig(*files):
    h = hashlib.sha256()
    for p in files:
        with p.open("rb") as f:
            for block in iter(lambda:f.read(1048576),b""): h.update(block)
    return h.hexdigest()
def read(p):
    with p.open(encoding="utf-8-sig") as fp: return list(csv.DictReader(fp))
def find(rows, **query):
    row, = [r for r in rows if all(r[k]==str(v) for k,v in query.items())]
    return row
def write(p, rows):
    with (here/p).open("w",encoding="utf8",newline="") as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        c.writeheader()
        c.writerows(rows)
def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
def expand(x):
    return np.c_[x, (x/amp).mean(axis=1)]
def groupmean(x,g):
    return np.array([x[g==i].mean(axis=0) for i in np.unique(g)])
def ci(x):
    return list(np.quantile(x,[.025,.975]))
def boot(g):
    n=len(np.unique(g))
    return np.random.default_rng(4601).integers(n,size=(5000,n))
def triple(row,k,x,j):
    row[k]=x.mean()
    row[k+'_lo'],row[k+'_hi']=ci(x[j].mean(axis=1))

origin = read(r54/'effects.csv')
structure = read(r63/'effects.csv')
calls = read(docs/'decision_audit01/disagreement.csv')
limits = read(r55/'limits.csv')
background=read(r55/'metrics.csv')
seal=np.load(s55/'sealed.npz')
assert str(seal['src'])==sig(*(r55/k for k in ['common55.py','cache55.py','monitor55.py','protocol.md']),
   runs/'s46_codex/param2.npz',s54/'frozen.npz',*(s55/f'cal_{k}.npz' for k in [A,'rand42','rand123','rand789']))
fit=np.load(s54/'fit_parallel_pre.npz')
assert str(fit['source'])==sig(s54/'prepared.npz') and str(fit['key'])==A
assert fit['beta'].shape==(3,30,64)
coef=fit['beta'][:,:,-2].T
master=np.load(runs/'anchor01/starts.npz')
sets=[set(master['g'][master['p']==j]) for j in range(4)]
assert list(map(len,sets))==[27,17,30,30] and sets[2]==sets[3]
assert len(set.union(*sets))==74 and min(np.diff(np.sort(master['t'])))>=800
for j in range(2): assert max(master['t'][master['p']==j])+800<=min(master['t'][master['p']==j+1])
assert set(seal['g'])==sets[1]
def bound(name):
    v=seal['bounds'][list(seal['method']).index(name)]
    val=v[:3]*v[3]
    lim=find(limits,model=name)
    same(val,[float(lim['bound'+k]) for k in 'NPT'])
    return val
ba,bb=bound(A),bound(B)
parts=[]; losses=[]; decisions=[]
def model(tag,focus,g,o,i,raw):
    j=boot(g)
    e,step=abs(o),abs(i-o)
    gain=e-abs(i)
    cap=np.minimum(e,step)
    assert np.max(gain-cap)<1.e-10
    # Loss of a wrong-way move versus an overshoot that does more harm than good.
    wrong=(o*(o-i)<0)
    terms=dict(O=e,I=abs(i),native_head=abs(raw),step=step,
        cap=cap,benefit=np.maximum(gain,0),harm=np.maximum(-gain,0),
        wrong_loss=np.maximum(-gain,0)*wrong,other_loss=np.maximum(-gain,0)*(~wrong),
        gain=gain)
    gm={k:groupmean(expand(v.mean(axis=1)),g) for k,v in terms.items()}
    same(gm['gain'],gm['benefit']-gm['harm'])
    same(gm['harm'],gm['wrong_loss']+gm['other_loss'])
    for c,ch in enumerate(channels):
        row=dict(clock=tag,scope=focus,channel=ch,windows=len(g),segments=len(gm['O']))
        for k,v in gm.items():row[k]=v[:,c].mean()
        ref=find(structure,clock=tag,condition=focus,arm='I',control='O',channel=ch)
        same([row['O'],row['I']],[float(ref['baseline']),float(ref['candidate'])])
        for k in ['gain','cap']:
            triple(row,k,gm[k][:,c],j)
            row[k+'_pct']=100*row[k]/row['O']
            row[k+'_pct_lo'],row[k+'_pct_hi']=ci(100*gm[k][:,c][j].mean(1)/gm['O'][:,c][j].mean(1))
        parts.append(row)

def monitor(tag,focus,g,a,b):
    j=boot(g)
    za,zb=a.mean(1),b.mean(1)
    L1,L2=expand(abs(a).mean(1)),expand(abs(b).mean(1))
    J1,J2=expand(abs(za)),expand(abs(zb))
    K1,K2=L1-J1,L2-J2
    for x,l in [(a,K1),(b,K2)]:
        same(l,expand(2*np.minimum(np.maximum(x,0).mean(1),np.maximum(-x,0).mean(1))))
    for c,ch in enumerate(channels):
        row=dict(clock=tag,scope=focus,channel=ch,windows=len(g),segments=len(np.unique(g)))
        for k,l,r in [('L',L1,L2),('J',J1,J2),('K',K1,K2)]:
            x,y=groupmean(l[:,c],g),groupmean(r[:,c],g)
            row[k+'_A']=x.mean(); row[k+'_B']=y.mean()
            triple(row,k+'_gain',y-x,j)
        same(row['L_gain'],row['K_gain']+row['J_gain'])
        if ch=='joint':
            ref=find(origin,clock=tag,condition=focus+'480',control=B)
            same([row['L_A'],row['L_B']],[float(ref['pretrained']),float(ref['baseline'])])
        losses.append(row)
    ca,cb=abs(za)>ba,abs(zb)>bb
    ja,jb=ca.any(1),cb.any(1)
    for name,x in [(A,ja),(B,jb)]:
        same(groupmean(x,g).mean(),float(find(background,clock=tag,subset=focus,model=name)['bg']))
    t=find(calls,clock=tag,scope=focus,control=B)
    for name,x in [('both',ja&jb),('A_only',ja&~jb),('B_only',jb&~ja),('neither',~ja&~jb)]:
        assert x.sum()==int(t[name])
    d,D=abs(za-zb),abs(a-b).mean(1)
    assert np.max(d-D)<1.e-10
    for c,ch in enumerate(channels):
        single=c<3
        sel=[c] if single else [0,1,2]
        aa,bb0=ca[:,sel].any(1),cb[:,sel].any(1)
        diff=aa^bb0
        row=dict(clock=tag,scope=focus,channel=ch,windows=len(g),segments=len(np.unique(g)))
        flags=dict(A_only=aa&~bb0,B_only=bb0&~aa,both=aa&bb0,differ=diff,
                   masked=diff&~(ja^jb))
        prev=diff
        for key,r in [('small',d),('large',D)]:
            safe_no=(~bb0)&((abs(zb)+r<=ba)[:,sel]).all(1)
            safe_yes=bb0&((abs(zb)-r>ba)[:,sel]).any(1)
            free=~(safe_no|safe_yes)
            assert not np.any(prev&~free)
            prev=free
            flags.update({key+'_stable_no':safe_no,key+'_stable_yes':safe_yes,key+'_open':free})
        for k,v in flags.items():
            row[k]=int(v.sum())
            row[k+'_pct']=100*groupmean(v,g).mean()
        decisions.append(row)

for tag,refname,no,n,m in [('original','episodes',2,17708,533),('other','offset',3,17652,504)]:
    arc=np.load(s55/f'{tag}.npz')
    ref=np.load(runs/f's46_codex/{refname}.npz')
    old=np.load(runs/f's49_codex/{tag}_{A}.npz')
    new=np.load(s63/f'{tag}_{A}.npz')
    assert str(arc['src'])==str(seal['src'])
    assert str(new['source'])==sig(r63/'protocol.md',r63/'forward.py',s54/'frozen.npz')
    assert new['replay'].item()<.003
    h=arc['phase']==2
    ix=arc['i'][h]
    assert np.array_equal(old['i'],arc['i']) and np.array_equal(ix,np.flatnonzero(ref['p']==2))
    assert np.array_equal(new['take'],np.flatnonzero(h))
    g=arc['g'][h]; active=arc['active'][h]
    assert np.array_equal(g,ref['g'][ix]) and np.array_equal(active,ref['active'][ix])
    assert np.array_equal(g,master['g'][master['p']==no])
    assert np.array_equal(ref['t'][ix],master['t'][master['p']==no])
    assert len(g)==n and active.sum()==m
    a,b=[arc['blocks_'+k][h] for k in [A,B]]
    same(a.mean(1),arc[A][h]);same(b.mean(1),arc[B][h])
    orig=old['val'][0,h].astype(float)
    out,inn=new['y'].astype(float)
    # The baseline sign is target minus prediction; only column -2 can change.
    o=a-(out-orig)*coef
    i=a-(inn-orig)*coef
    same(o-i,(inn-out)*coef)
    assert np.isfinite(o+i+a+b).all()
    model(tag,'first96',g,o[:,:6],i[:,:6],(inn-out)[:,:6])
    model(tag,'active480',g[active],o[active],i[active],(inn-out)[active])
    monitor(tag,'all',g,a,b)
    monitor(tag,'active',g[active],a[active],b[active])
assert len(parts)==len(losses)==len(decisions)==16
for file,rows in [('structure.csv',parts),('loss.csv',losses),('decision.csv',decisions)]:
    write(file,rows)
    print(file,len(rows),sig(here/file))
