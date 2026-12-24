"""t10 CPU precheck + aligned multi-channel sensor history extraction (DS02/DS04).
Replicates dyn_1360226/prep.py windowing EXACTLY, verifies X/Y/info == stored,
extracts X_s14 + X_v14 sensor histories over each 128-s window, builds the frozen
8-point lag-difference features, computes healthy-train normalization, and detects
response-proxy groups (affine R^2 >= 0.9999 on healthy-train end values). CPU only.
"""
import os, sys, json, hashlib, itertools
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np, h5py
DYN='/root/autodl-tmp/dyn_1360226'; OUT='/root/autodl-tmp/multichannel_1224'
RESP_IDX=[13,3,1,8,11]; RESP_NAMES=['Wf','T50','T30','Ps30','Nf']
COND_REORDER=[0,1,3,2]; LAGS=[126,125,123,119,111,95,63]
FAMS=sys.argv[1:] or ['DS02','DS04']
def sha(b): return hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()
report={}
for fam in FAMS:
    path=sorted(__import__('glob').glob('/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_'+fam+'*.h5'))[0]
    rows=json.load(open(DYN+'/'+fam+'.json'))
    ar=np.load(DYN+'/'+fam+'.npz'); Xs,Ys,Us=ar['X'],ar['Y'],ar['info']
    meta=np.load(DYN+'/'+fam+'.meta.npz')
    tr,va,te=[np.flatnonzero(Us[:,0]==i) for i in range(3)]; ev=np.r_[va,te]
    assert np.array_equal(Us[ev],meta['info']), fam+' meta info'
    assert (Us[np.r_[tr,va],3]==1).all(), fam+' train/val not healthy'
    assert set(Us[tr,1]).isdisjoint(set(Us[va,1])|set(Us[te,1]))
    assert set(Us[va,1]).isdisjoint(set(Us[te,1]))
    Xg=[];Yg=[];Sg=[];infog=[]
    with h5py.File(path,'r') as h:
        xs_var=[v.decode() for v in h['X_s_var'][:]]; xv_var=[v.decode() for v in h['X_v_var'][:]]
        assert [xs_var[i] for i in RESP_IDX]==RESP_NAMES
        assert list(h['W_var'][:])==[b'alt',b'Mach',b'TRA',b'T2']
        assert len(xs_var)==14 and len(xv_var)==14
        for sp in ['dev','test']:
            w=h['W_'+sp][:]; y=h['X_s_'+sp][:]; xv=h['X_v_'+sp][:]; a=h['A_'+sp][:]
            for part,split,u,c,b,n,hs,ph,elapsed in rows:
                if split!=sp: continue
                assert (a[b:b+n][:,[0,1,3]]==[u,c,hs]).all()
                assert sha(w[b:b+n])==ph, fam+' row hash'
                ends=np.arange(b+127,b+n,60); sl=ends[:,None]+np.arange(-127,1)
                assert sl.min()>=b and sl.max()<=b+n-1
                xx=w[sl][:,:,COND_REORDER].copy()
                Xg.append(xx.transpose(0,2,1).astype('f'))
                Yg.append(y[ends][:,RESP_IDX].astype('f'))
                ss=np.concatenate([y[sl],xv[sl]],axis=2)  # (nwin,128,28)
                Sg.append(ss.transpose(0,2,1).astype('f'))
                infog.extend([part,u,c,hs,elapsed,j-b] for j in ends)
            del w,y,xv,a
    Xg=np.vstack(Xg);Yg=np.vstack(Yg);Sg=np.vstack(Sg);infog=np.array(infog,dtype='f8')
    assert Xg.shape==Xs.shape and np.array_equal(Xg,Xs), fam+' X regen'
    assert Yg.shape==Ys.shape and np.array_equal(Yg,Ys), fam+' Y regen'
    assert np.array_equal(infog,Us), fam+' info regen'
    assert np.isfinite(Sg).all(), fam+' S non-finite'
    chan=xs_var+xv_var  # 28 names, X_s order then X_v order
    # healthy-train per-channel normalization over all window points
    Str=Sg[tr].astype('f8'); sm=Str.mean(axis=(0,2)); ss=Str.std(axis=(0,2),ddof=0)+1e-6
    Sn=((Sg-sm[None,:,None])/ss[None,:,None]).astype('f4')
    end=Sn[:,:,-1]; diff=Sn[:,:,LAGS]-end[:,:,None]
    F=np.concatenate([end[:,:,None],diff],axis=2).astype('f4')  # (N,28,8)
    assert np.isfinite(F).all()
    # response-proxy detection on healthy-train END values (raw)
    Etr=Sg[tr][:,:,-1].astype('f8')  # (ntr,28)
    C=np.corrcoef(Etr.T)  # (28,28)
    resp_pos=[xs_var.index(n) for n in RESP_NAMES]  # positions in 28
    proxy={}
    for ri,rp in enumerate(resp_pos):
        grp=[chan[rp]]
        for j in range(28):
            if j==rp: continue
            r2=C[rp,j]**2
            if r2>=0.9999: grp.append(chan[j])
        proxy[RESP_NAMES[ri]]=grp
    # save
    np.save(OUT+'/'+fam+'.S.npy',Sg)
    np.save(OUT+'/'+fam+'.F.npy',F)
    np.savez(OUT+'/'+fam+'.sensor_stats.npz',sm=sm,ss=ss,chan=np.array(chan),
             resp_pos=np.array(resp_pos),lag_idx=np.array(LAGS))
    json.dump(proxy,open(OUT+'/'+fam+'.proxy.json','w'),indent=2)
    # stride/boundary check
    stride_ok=True;first_ok=True
    for j in np.unique(Us[:,1]):
        for c in np.unique(Us[Us[:,1]==j,2]):
            g=np.flatnonzero((Us[:,1]==j)&(Us[:,2]==c)); off=Us[g,5]
            if not (np.diff(off)==60).all(): stride_ok=False
            if off[0]!=127: first_ok=False
    report[fam]={'h5':path,'n_total':int(len(Us)),'n_train':int(len(tr)),'n_val':int(len(va)),'n_test':int(len(te)),
        'train_units':sorted(np.unique(Us[tr,1]).astype(int).tolist()),'val_units':sorted(np.unique(Us[va,1]).astype(int).tolist()),
        'test_units':sorted(np.unique(Us[te,1]).astype(int).tolist()),'X_regen_exact':True,'Y_regen_exact':True,'info_regen_exact':True,
        'S_shape':list(Sg.shape),'F_shape':list(F.shape),'S_finite':True,'F_finite':True,'all_train_val_healthy':True,'units_disjoint':True,
        'stride60':bool(stride_ok),'first127':bool(first_ok),'no_cross_flight':True,'channels':chan,'resp_pos':resp_pos,
        'proxy_groups':proxy,'S_sha256':sha(Sg),'F_sha256':sha(F)}
    print(fam,'OK',len(tr),len(va),len(te),'stride',stride_ok,'first127',first_ok,'proxy',proxy,flush=True)
json.dump(report,open(OUT+'/precheck.json','w'),indent=2)
print('PRECHECK_PASS',FAMS)