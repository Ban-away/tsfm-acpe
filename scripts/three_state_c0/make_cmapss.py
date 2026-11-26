data = open("/root/autodl-tmp/scripts/p0_ncm.py", "rb").read()

def rep(old, new, label):
    global data
    o = old.encode(); n = new.encode()
    assert data.count(o) == 1, f"{label}: {data.count(o)}"
    data = data.replace(o, n)
    print("ok:", label)

rep('DS_PATHS = {"DS02":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5","DS04":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS04.h5","DS07":"/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS07.h5"}\nDS_PATH = DS_PATHS[args.dataset]\ncfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS_PATH,"data.dataset":args.dataset})',
    'cfg_data = load_config(None, {"data.kind":"cmapss","data.path":"/root/autodl-tmp/data/C-MAPSS","data.dataset":args.dataset})',
    "cfg_cmapss")
rep('N_CH = len(adapter.var_names()[0]); N_W = 4',
    'N_CH = len(adapter.var_names()[0]); N_W = len(adapter.var_names()[1])',
    "nw_dynamic")
rep('labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")',
    'labels_df = adapter.build_labels()',
    "labels_cmapss")
rep('if args.dataset == "DS02":\n    tu = [2,5,10,16,18]; TEST = [11,14,15,20]\nelse:\n    tu = [1,2,3,4,5,6]; TEST = [7,8,9,10]',
    'tu = list(adapter.units(("calib","hold"))); TEST = list(adapter.units(("test",)))',
    "split_cmapss")
rep('        for t in wt:\n            if t+1<len(cyc) and cyc[t+1]<3:\n                unit_windows.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))',
    '        _lab=label_row(labels_df,u); _ts=int(_lab.t_s_row)-ud["first_row"]\n        for t in wt:\n            if t+1<_ts:\n                unit_windows.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))',
    "train_filter_ts")
open("/root/autodl-tmp/scripts/p0_cmapss.py", "wb").write(data)
print("written p0_cmapss.py")
