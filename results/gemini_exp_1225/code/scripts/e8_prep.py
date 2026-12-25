"""e8_prep.py — E8预备（gate2/3前合法prep，不跳门控）：
DS07 Yseq补齐（13/14→14/14）+ 14子集Yseq端点==prepared Y_raw对齐核验 + e8stats核验
+ 冻结划分/机组互斥核验 + chronos2冠军缓存就绪核验。输出 e8_prep_report.json。
E8-Orig全微调正式训练须gate2/3过（本脚本仅prep）。
"""
import sys, json, glob, hashlib, itertools
sys.path.insert(0, '/root/autodl-tmp/gemini_exp_1225/code')
from pathlib import Path
import numpy as np, h5py
from src.data.build_labels import resolve_h5_path
from src.data.schema import RESP_XS_IDX, RESP_NAMES, COND_REORDER_IDX, FIRST_END_OFFSET, DECISION_STRIDE, FROZEN_DEV_SPLITS, AGTF30_REQ_XA_IDX, is_ncmapss

OUT = Path('/root/autodl-tmp/gemini_exp_1225')
E8D = Path('/root/autodl-tmp/e8_1224')
DATA = Path('/root/autodl-tmp/data')
ALL14 = ['DS01','DS02','DS03','DS04','DS05','DS06','DS07','DS08a','DS08c','HPC','HPT','HPTLPT','LPCHPC','ALL']
RESP = list(RESP_XS_IDX); LAGS = [126,125,123,119,111,95,63]

def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def regen_yseq(fam):
    rows = json.load(open(OUT/'labels'/f'{fam}.json', encoding='utf-8'))
    h5p = resolve_h5_path(fam, DATA)
    nc = is_ncmapss(fam)
    Yseq=[]; info=[]; Yend=[]
    with h5py.File(h5p,'r') as h:
        for sp in ['dev','test']:
            w=h['W_'+sp][:]; y=h['X_s_'+sp][:]; a=h['A_'+sp][:]
            req=h['X_a_'+sp][:,AGTF30_REQ_XA_IDX] if not nc else None
            for part,split,u,c,b,n,hs,ph,el in rows:
                if split!=sp: continue
                ends=np.arange(b+FIRST_END_OFFSET,b+n,DECISION_STRIDE)
                if len(ends)==0: continue
                sl=ends[:,None]+np.arange(-FIRST_END_OFFSET,1)
                Yseq.append(y[sl][:,:,RESP].transpose(0,2,1).astype('f'))
                Yend.append(y[ends][:,RESP].astype('f'))
                info.extend([part,u,c,hs,el,int(j-b)] for j in ends)
            del w,y,a
    Yseq=np.vstack(Yseq); Yend=np.vstack(Yend); info=np.asarray(info,'f8')
    return Yseq, Yend, info

report={'subsets':{}}
for fam in ALL14:
    r={}
    prep_meta=np.load(OUT/'prepared'/fam/'meta.npz', allow_pickle=True)
    pinfo=prep_meta['info']; ptr,pva,pte=prep_meta['tr_idx'],prep_meta['va_idx'],prep_meta['te_idx']
    Yraw=np.load(OUT/'prepared'/fam/'Y_raw.npy')
    ys_f=E8D/f'{fam}.Yseq.npy'
    if not ys_f.exists():
        Yseq,Yend,info=regen_yseq(fam)
        r['regen']=True
        r['info_exact']=bool(np.array_equal(info,pinfo))
        r['yend_exact']=bool(np.array_equal(Yend,Yraw))
        assert r['info_exact'] and r['yend_exact'], f'{fam} regen alignment fail'
        np.save(ys_f, Yseq)
        Ytr=Yseq[ptr].astype('f8'); mx=Ytr.mean((0,2)); sx=Ytr.std((0,2),ddof=0)+1e-6
        np.savez(E8D/f'{fam}.e8stats.npz', mx=mx,sx=sx,ym=prep_meta['ym'],sy=prep_meta['sy'],stats_sha256=sha(np.concatenate([mx,sx])))
        r['yseq_shape']=list(Yseq.shape)
    else:
        Yseq=np.load(ys_f, mmap_mode='r')
        r['regen']=False
        r['yseq_end_exact']=bool(np.array_equal(np.asarray(Yseq[:,:,-1]), Yraw))
        r['yseq_shape']=list(Yseq.shape)
    st=np.load(E8D/f'{fam}.e8stats.npz')
    r['e8stats_ym_sy_close']=bool(np.allclose(st['ym'],prep_meta['ym'],atol=1e-9) and np.allclose(st['sy'],prep_meta['sy'],atol=2e-8))
    r['train_val_healthy']=bool((pinfo[np.r_[ptr,pva],3]==1).all())
    r['units_disjoint']=bool(set(pinfo[ptr,1]).isdisjoint(set(pinfo[pva,1])|set(pinfo[pte,1])) and set(pinfo[pva,1]).isdisjoint(set(pinfo[pte,1])))
    if fam in FROZEN_DEV_SPLITS:
        sp=FROZEN_DEV_SPLITS[fam]
        r['frozen_splits']=bool(sorted(int(u) for u in np.unique(pinfo[ptr,1]))==sorted(sp['train']) and sorted(int(u) for u in np.unique(pinfo[pva,1]))==sorted(sp['val']) and sorted(int(u) for u in np.unique(pinfo[pte,1]))==sorted(sp['test']))
    r['chronos2_cache']=(OUT/'cache'/fam/'chronos2.tokens.npy').exists()
    r['n_train']=int(len(ptr)); r['n_val']=int(len(pva)); r['n_test']=int(len(pte))
    ok = r.get('yseq_end_exact', r.get('yend_exact', False)) and r['e8stats_ym_sy_close'] and r['train_val_healthy'] and r['units_disjoint'] and r.get('frozen_splits', True) and r['chronos2_cache']
    r['status']='PASS' if ok else 'FAIL'
    report['subsets'][fam]=r
    print(fam, r['status'], 'regen' if r['regen'] else 'cached', 'cache' if r['chronos2_cache'] else 'NOCACHE', flush=True)
report['all_pass']=all(s['status']=='PASS' for s in report['subsets'].values())
report['yseq_coverage']=sum(1 for f in ALL14 if (E8D/f'{f}.Yseq.npy').exists())
json.dump(report, open(OUT/'e8_prep_report.json','w'), indent=2, default=str)
print('E8_PREP', 'ALL_PASS' if report['all_pass'] else 'HAS_FAIL', 'Yseq', report['yseq_coverage'],'/14')
