s = open("/root/autodl-tmp/scripts/p0_cmapss.py", encoding="utf-8").read()

# 1) replace data config block
start = s.index('cfg_data = load_config(None, {"data.kind":"cmapss"')
end_marker = 'TEST = [u for u in _all_te if u not in tu][:4]'
end = s.index(end_marker) + len(end_marker)
skab_setup = '''import pandas as pd, glob
SKAB_DIR = "/root/autodl-tmp/data/SKAB/data"
SENSORS = ["Accelerometer1RMS","Accelerometer2RMS","Current","Pressure","Temperature","Thermocouple","Volume Flow RateRMS"]
N_CH = 7; N_W = 1
_af = pd.read_csv(f"{SKAB_DIR}/anomaly-free/anomaly-free.csv", sep=";")
_scenarios = []
for f in sorted(glob.glob(f"{SKAB_DIR}/valve1/*.csv")) + sorted(glob.glob(f"{SKAB_DIR}/valve2/*.csv")):
    d = pd.read_csv(f, sep=";")
    cp = d.index[d.changepoint>0]
    if len(cp): ts = int(cp[0])
    elif (d.anomaly>0).any(): ts = int(d.index[d.anomaly>0][0])
    else: ts = len(d)
    _scenarios.append((f, d, ts))
log(f"SKAB: train rows {len(_af)}, test scenarios {len(_scenarios)}, N_CH={N_CH}, N_W={N_W}")'''
s = s[:start] + skab_setup + s[end:]

# 2) replace load function
fs = s.index('def load_data_split_ncmapss(W, STR, val_ratio=0.2):')
fe_marker = 'return train_tensors, val_tensors, mx, sx, mw, sw, test_data'
fe = s.index(fe_marker, fs) + len(fe_marker)
skab_func = '''def load_data_split_skab(W, STR, val_ratio=0.2):
    Xaf = _af[SENSORS].to_numpy(np.float32); Waf = _af[["Voltage"]].to_numpy(np.float32)
    mx = Xaf.mean(0); sx = Xaf.std(0)+1e-6; mw = Waf.mean(0); sw = Waf.std(0)+1e-6
    wt = window_ends(Xaf.shape[0],W,1,STR)
    wins = [(Xaf[t-W+1:t+1], Waf[t-W+1:t+1].mean(0)) for t in wt]
    n_val = max(1,int(len(wins)*val_ratio))
    val_windows = wins[:n_val]; train_windows = wins[n_val:]
    train_tensors = [(torch.tensor(((x-mx)/sx).T,dtype=torch.float32), torch.tensor((w-mw)/sw,dtype=torch.float32)) for x,w in train_windows]
    val_tensors = [(torch.tensor(((x-mx)/sx).T,dtype=torch.float32), torch.tensor((w-mw)/sw,dtype=torch.float32)) for x,w in val_windows]
    test_data = {}
    for i,(f,d,ts) in enumerate(_scenarios):
        X = d[SENSORS].to_numpy(np.float32); Wm = d[["Voltage"]].to_numpy(np.float32)
        wt = np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        test_data[i] = {"X":X,"Wm":Wm,"cyc":np.arange(len(X)),"t_s":ts,
            "y":(wt+1)>=ts,"yl":(wt+1)>=(ts+0.5*(len(X)-ts)),"ye":((wt+1)>=ts)&((wt+1)<(ts+0.5*(len(X)-ts))),"wt":wt}
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data'''
s = s[:fs] + skab_func + s[fe:]

# 3) replace call
s = s.replace('load_data_split_ncmapss(W, STR)', 'load_data_split_skab(W, STR)')
open("/root/autodl-tmp/scripts/p0_skab.py","w",encoding="utf-8").write(s)
print("written p0_skab.py; skab_func:", s.count("load_data_split_skab"), "scenarios:", s.count("_scenarios"))
