# -*- coding: utf-8 -*-
"""③末窗协议评估（不改协议,原件保留）：wt+1==len末窗(整除60机组)剔除前后窗数/指标差异。
HPTLPT u3/ALL u11/LPCHPC u10风险。用T19真实npz分数重算,报captain转用户核定。"""
import h5py, numpy as np, json, os, sys
sys.path.insert(0, "/root/autodl-tmp/code/scripts/three_state_c0")
import p1a_eval
O = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30"
D = "/root/autodl-tmp/data/AGTF30"
W = 60; STR = 60
CASES = {"HPTLPT": ("AGTF30_HPTLPT.h5", 3), "ALL": ("AGTF30_ALL.h5", 11), "LPCHPC": ("AGTF30_LPCHPC.h5", 10)}
report = {}
for variant, (fn, risk_u) in CASES.items():
    f = h5py.File(f"{D}/{fn}", "r")
    A = f["A_test"][:]
    # 各test机组行数
    rows = {int(u): int((A[:, 0] == u).sum()) for u in np.unique(A[:, 0]).astype(int)}
    div60 = [u for u, n in rows.items() if n % 60 == 0]
    f.close()
    # 用full臂npz评估
    npzp = f"{O}/raw_scores/t19_{variant}_full_s42.npz"
    if not os.path.exists(npzp):
        report[variant] = {"npz_missing": True}; continue
    z = np.load(npzp)
    s, y, yl, units, wt = z["scores"], z["y"], z["yl"], z["units"], z["wt"]
    # 末窗标记：每机组max wt且wt+1==该机组行数
    last_mask = np.zeros(len(s), bool)
    for u in np.unique(units):
        um = units == u
        maxwt = wt[um].max()
        n = rows.get(int(u), 0)
        if maxwt + 1 == n:   # 末窗wt+1==len
            last_mask[um & (wt == maxwt)] = True
    n_last = int(last_mask.sum())
    cfg = json.load(open(f"{O}/configs/t19_{variant}_full_s42.json"))
    thr = cfg["threshold_p99"]
    full_ev = p1a_eval.full_eval(s, z["val_scores"], y, yl, units, threshold=thr)
    keep = ~last_mask
    trim_ev = p1a_eval.full_eval(s[keep], z["val_scores"], y[keep], yl[keep], units[keep], threshold=thr)
    report[variant] = {"risk_unit": risk_u, "units_divisible_by_60": div60,
                       "n_test_windows": int(len(s)), "n_last_windows_wt1_eq_len": n_last,
                       "full_composite5": full_ev["composite5"], "trim_composite5": trim_ev["composite5"],
                       "delta_composite5": (full_ev["composite5"] - trim_ev["composite5"]) if full_ev["composite5"] and trim_ev["composite5"] else None,
                       "full_auc_late": full_ev["auc_late"], "trim_auc_late": trim_ev["auc_late"],
                       "note": "末窗X[len-60:len]数据有效,wt+1==len为窗尾exclusive边界;剔除属协议变更须用户核定"}
    print(f"{variant}: div60={div60} n_last={n_last} full_comp={full_ev['composite5']:.4f} trim_comp={trim_ev['composite5']:.4f}")
json.dump(report, open(f"{O}/summary/t19_lastwindow_eval.json", "w"), ensure_ascii=False, indent=1)
print("T19_LASTWINDOW_EVAL_DONE")
