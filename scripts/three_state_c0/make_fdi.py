s = open("/root/autodl-tmp/scripts/p0_skab.py", encoding="utf-8").read()

# replace SKAB setup block
start = s.index('import pandas as pd, glob\nSKAB_DIR')
end_marker = 'log(f"SKAB: train rows {len(_af)}, test scenarios {len(_scenarios)}, N_CH={N_CH}, N_W={N_W}")'
end = s.index(end_marker) + len(end_marker)
fdi_setup = '''import pandas as pd
FDI_DIR = "/root/autodl-tmp/data/FDI-Bench/DS04/parquet"
OBS = [c for c in pd.read_parquet(f"{FDI_DIR}/train.parquet").columns if c.endswith("_obs")]
N_CH = len(OBS); N_W = 4
CC = ["XM","ALT","DTISA","EPR"]
def _engines(path):
    d = pd.read_parquet(path)
    d["fon"] = ((d.fault_a_on+d.fault_b_on+d.fault_c_on)>0).astype(int)
    out = []
    for eid, grp in d.groupby("engine_id"):
        grp = grp.sort_values("flight_cycle")
        X = grp[OBS].to_numpy(np.float32); Wm = grp[CC].to_numpy(np.float32)
        ts = int(np.argmax(grp.fon.values)) if grp.fon.any() else len(grp)
        out.append((eid, X, Wm, ts))
    return out
_train_eng = _engines(f"{FDI_DIR}/train.parquet")
_test_eng = _engines(f"{FDI_DIR}/test.parquet")
log(f"FDI-DS04: train engines {len(_train_eng)}, test engines {len(_test_eng)}, N_CH={N_CH}, N_W={N_W}")'''
s = s[:start] + fdi_setup + s[end:]

# replace load function
fs = s.index('def load_data_split_skab(W, STR, val_ratio=0.2):')
fe_marker = 'return train_tensors, val_tensors, mx, sx, mw, sw, test_data'
fe = s.index(fe_marker, fs) + len(fe_marker)
fdi_func = '''def load_data_split_fdi(W, STR, val_ratio=0.2):
    allX = np.concatenate([e[1] for e in _train_eng]); allW = np.concatenate([e[2] for e in _train_eng])
    mx = allX.mean(0); sx = allX.std(0)+1e-6; mw = allW.mean(0); sw = allW.std(0)+1e-6
    train_windows_all=[]; val_windows=[]
    for eid,X,Wm,ts in _train_eng:
        wt = window_ends(X.shape[0],W,1,STR)
        uw = [(X[t-W+1:t+1], Wm[t-W+1:t+1].mean(0)) for t in wt if t+1<ts]
        if not uw: continue
        n_val = max(1,int(len(uw)*val_ratio))
        val_windows.extend(uw[:n_val]); train_windows_all.extend(uw[n_val:])
    train_tensors = [(torch.tensor(((x-mx)/sx).T,dtype=torch.float32), torch.tensor((w-mw)/sw,dtype=torch.float32)) for x,w in train_windows_all]
    val_tensors = [(torch.tensor(((x-mx)/sx).T,dtype=torch.float32), torch.tensor((w-mw)/sw,dtype=torch.float32)) for x,w in val_windows]
    test_data = {}
    for eid,X,Wm,ts in _test_eng:
        wt = np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        test_data[eid] = {"X":X,"Wm":Wm,"cyc":np.arange(len(X)),"t_s":ts,
            "y":(wt+1)>=ts,"yl":(wt+1)>=(ts+0.5*(len(X)-ts)),"ye":((wt+1)>=ts)&((wt+1)<(ts+0.5*(len(X)-ts))),"wt":wt}
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data'''
s = s[:fs] + fdi_func + s[fe:]
s = s.replace('load_data_split_skab(W, STR)', 'load_data_split_fdi(W, STR)')
s = s.replace('ud0_X = _af[SENSORS].to_numpy(np.float32)[:W]', 'ud0_X = _train_eng[0][1][:W]')
open("/root/autodl-tmp/scripts/p0_fdi.py","w",encoding="utf-8").write(s)
print("written p0_fdi.py; fdi_func:", s.count("load_data_split_fdi"), "engines:", s.count("_train_eng"))
