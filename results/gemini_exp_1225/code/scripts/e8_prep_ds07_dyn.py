"""e8_prep_ds07_dyn.py — 补齐DS07的dyn_1360226 npz/meta + e8stats mw/sw（E8-Orig全微调用）。
逐式对齐t11_prep.py逻辑，与gemini prepared/DS07 info/Y逐位核验。仅DS07（其余13子集已就绪）。
"""
import sys, json, hashlib, itertools
sys.path.insert(0, '/root/autodl-tmp/gemini_exp_1225/code')
from pathlib import Path
import numpy as np, h5py
from src.data.build_labels import resolve_h5_path
from src.data.schema import RESP_XS_IDX, COND_REORDER_IDX, FIRST_END_OFFSET, DECISION_STRIDE, AGTF30_REQ_XA_IDX, is_ncmapss

OUT = Path('/root/autodl-tmp/gemini_exp_1225')
DYN = Path('/root/autodl-tmp/dyn_1360226')
E8D = Path('/root/autodl-tmp/e8_1224')
DATA = Path('/root/autodl-tmp/data')
fam = 'DS07'
RESP = list(RESP_XS_IDX); COND = list(COND_REORDER_IDX)
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

rows = json.load(open(OUT/'labels'/f'{fam}.json', encoding='utf-8'))
h5p = resolve_h5_path(fam, DATA); nc = is_ncmapss(fam)
X=[]; Y=[]; info=[]
with h5py.File(h5p,'r') as h:
    for sp in ['dev','test']:
        w=h['W_'+sp][:]; y=h['X_s_'+sp][:]; a=h['A_'+sp][:]
        req=h['X_a_'+sp][:,AGTF30_REQ_XA_IDX] if not nc else None
        for part,split,u,c,b,n,hs,ph,el in rows:
            if split!=sp: continue
            assert (a[b:b+n][:,[0,1,3]]==[u,c,hs]).all()
            assert sha(w[b:b+n])==ph, 'row hash'
            ends=np.arange(b+FIRST_END_OFFSET,b+n,DECISION_STRIDE)
            if len(ends)==0: continue
            sl=ends[:,None]+np.arange(-FIRST_END_OFFSET,1)
            xx=w[sl][:,:,COND].copy()
            if not nc: xx[:,:,3]=req[sl]
            X.append(xx.transpose(0,2,1).astype('f'))
            Y.append(y[ends][:,RESP].astype('f'))
            info.extend([part,u,c,hs,el,int(j-b)] for j in ends)
        del w,y,a
X=np.vstack(X); Y=np.vstack(Y); info=np.asarray(info,'f8')
# 与 gemini prepared 逐位核验
pm=np.load(OUT/'prepared'/fam/'meta.npz', allow_pickle=True)
assert np.array_equal(info, pm['info']), 'info mismatch'
assert np.array_equal(Y, np.load(OUT/'prepared'/fam/'Y_raw.npy')), 'Y mismatch'
tr,va,te=[np.flatnonzero(info[:,0]==i) for i in range(3)]
assert (info[np.r_[tr,va],3]==1).all()
# meta (dynamic.py 逻辑, float64)
y=Y.astype('d'); cut=np.quantile(np.ptp(X[tr,3,-60:],axis=1),.75); dyn=np.ptp(X[:,3,-60:],axis=1)>cut
center=X[tr,:,-1].mean(0,dtype='d'); sd=X[tr,:,-1].std(0,dtype='d')
xn=(X-center[None,:,None])/sd[None,:,None]
ym=y[tr].mean(0); sy=y[tr].std(0); yn=(y-ym)/sy
curr=xn[:,:,-1].astype('d')
p=np.column_stack([np.ones(len(xn))]+[curr[:,ids].prod(1) for k in [1,2,3] for ids in itertools.combinations_with_replacement(range(4),k)])
m=p[tr].astype('d'); beta=np.linalg.solve(m.T@m+.001*np.eye(m.shape[1]),m.T@yn[tr])
res=yn-p@beta; scale=res[tr].std(0); ev=np.r_[va,te]
np.savez(DYN/f'{fam}.npz', X=X, Y=Y, info=info)
np.savez(DYN/f'{fam}.meta.npz', info=info[ev], dyn=dyn[ev], cut=cut, sy=sy, beta=beta, sd=sd, center=center, ym=ym, scale=scale)
np.save(DYN/f'{fam}.static.npy', res[ev].astype('f'))
# e8stats 补 mw/sw (cond 原始均值/标准差, 健康训练)
st=np.load(E8D/f'{fam}.e8stats.npz')
Ctr=X[tr].astype('f8').mean(-1); mw=Ctr.mean(0); sw=Ctr.std(0,ddof=0)+1e-6
np.savez(E8D/f'{fam}.e8stats.npz', mx=st['mx'], sx=st['sx'], mw=mw, sw=sw, ym=ym, sy=sy,
         stats_sha256=sha(np.concatenate([st['mx'],st['sx'],mw,sw])))
print('DS07 dyn prep OK: npz', X.shape, 'meta', 'e8stats mw/sw added; n_train', len(tr), 'n_val', len(va), 'n_test', len(te))
print('info/Y exact match gemini prepared: True')
