# -*- coding: utf-8 -*-
"""①不跨航班准备修正版（CPU,原网格test从119起+冻结原train/val再各自滤除跨航班,不重切20%）。
DS02主实验自定义test[11,14,15,20]含u20,train[2,5,10,16,18],1715/427/33692。
DS04/07官方dev/test。输入跨航班=cyc[wt-59]!=cyc[wt];可选wt+1同航班=cyc[wt+1]==cyc[wt](wt+1<len)。"""
import h5py, numpy as np, json
W = 60; STR = 60
DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set"

def healthy_wt(cyc):
    return [t for t in range(W - 1, len(cyc), STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
def test_wt(cyc):
    return [t for t in range(W - 1, len(cyc), STR) if t >= W]   # 原网格t>=60→从119起
def is_cross(cyc, t):
    return cyc[t - W + 1] != cyc[t]
def wt1_cross(cyc, t):
    return (t + 1 >= len(cyc)) or (cyc[t + 1] != cyc[t])

def split_train_val(dev_units, A):
    # 冻结原train/val（先切20%），再各自滤除
    tr = []; va = []
    for u in dev_units:
        cyc = A[A[:, 0] == u, 1].astype(int)
        hw = healthy_wt(cyc); nv = max(1, int(len(hw) * 0.2))
        va.extend((u, t) for t in hw[:nv]); tr.extend((u, t) for t in hw[nv:])
    return tr, va

def cyc_map(A):
    return {int(u): A[A[:, 0] == u, 1].astype(int) for u in np.unique(A[:, 0]).astype(int)}

def filt(pairs, cmap, mode):
    kept = 0
    for u, t in pairs:
        cyc = cmap[u]
        if mode == "input" and is_cross(cyc, t):
            continue
        if mode == "input_wt1" and (is_cross(cyc, t) or wt1_cross(cyc, t)):
            continue
        kept += 1
    return kept

report = {}
SPLITS = {"DS04": ("N-CMAPSS_DS04.h5", "official"), "DS07": ("N-CMAPSS_DS07.h5", "official"),
          "DS02": ("N-CMAPSS_DS02-006.h5", "custom")}
for ds, (fn, kind) in SPLITS.items():
    f = h5py.File(f"{DATA}/{fn}", "r"); Adev = f["A_dev"][:]; Atest = f["A_test"][:]
    if kind == "custom":
        dev_u = [2, 5, 10, 16, 18]; test_u = [11, 14, 15, 20]
        # u20在A_dev还是A_test? 自定义test含u20,需从对应分区取cyc
        Aall = np.vstack([Adev, Atest])
        tr, va = split_train_val(dev_u, Adev)
        te = [(u, t) for u in test_u for t in test_wt(Aall[Aall[:, 0] == u, 1].astype(int))]
        Atr = Adev; Ate = Aall
    else:
        dev_u = sorted(np.unique(Adev[:, 0]).astype(int).tolist())
        test_u = sorted(np.unique(Atest[:, 0]).astype(int).tolist())
        tr, va = split_train_val(dev_u, Adev)
        te = [(u, t) for u in test_u for t in test_wt(Atest[Atest[:, 0] == u, 1].astype(int))]
        Atr = Adev; Ate = Atest
    f.close()
    cmap_tr = cyc_map(Atr); cmap_te = cyc_map(Ate)
    res = {"original": {"train": len(tr), "val": len(va), "test": len(te)},
           "input_crossflight_removed": {"train": filt(tr, cmap_tr, "input"), "val": filt(va, cmap_tr, "input"), "test": filt(te, cmap_te, "input")},
           "input_wt1_crossflight_removed": {"train": filt(tr, cmap_tr, "input_wt1"), "val": filt(va, cmap_tr, "input_wt1"), "test": filt(te, cmap_te, "input_wt1")},
           "crossflight_count": {"train": len(tr) - filt(tr, cmap_tr, "input"), "val": len(va) - filt(va, cmap_tr, "input"), "test": len(te) - filt(te, cmap_te, "input")}}
    report[ds] = res
    print(f"{ds}: orig {res['original']} cross {res['crossflight_count']} → input滤除 {res['input_crossflight_removed']} / +wt1 {res['input_wt1_crossflight_removed']}")
report["note"] = "原网格test从119起(t>=W);冻结原train/val先切20%再各自滤除跨航班(不重切混入第二变量);DS02自定义test含u20;协议合规恢复line52,重训待Codex发令"
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/noncrossflight_prep_v2.json", "w"), ensure_ascii=False, indent=1)
print("NONCROSSFLIGHT_PREP_V2_DONE")
