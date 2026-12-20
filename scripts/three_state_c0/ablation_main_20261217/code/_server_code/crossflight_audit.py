# -*- coding: utf-8 -*-
"""①跨航班窗独立复核（CPU,按原始A cycle核窗首尾cyc[wt-W+1]!=cyc[wt]）。
DS04/07 train/val/test + T19已抽样索引。核实Codex计数,查用户批准例外(captain核无)。"""
import h5py, numpy as np, json, os
W = 60; STR = 60
DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set"
T19 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30"
AGTF = "/root/autodl-tmp/data/AGTF30"

def cross_count(cyc, wt):
    wt = np.asarray(wt)
    if len(wt) == 0:
        return 0, 0
    head = cyc[wt - W + 1]; tail = cyc[wt]
    return int((head != tail).sum()), len(wt)

def healthy_wt(cyc):
    return [t for t in range(W - 1, len(cyc), STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]

report = {}
for ds, fn in [("DS04", "N-CMAPSS_DS04.h5"), ("DS07", "N-CMAPSS_DS07.h5")]:
    f = h5py.File(f"{DATA}/{fn}", "r")
    Adev = f["A_dev"][:]; Atest = f["A_test"][:]
    dev_u = sorted(np.unique(Adev[:, 0]).astype(int).tolist())
    test_u = sorted(np.unique(Atest[:, 0]).astype(int).tolist())
    # train/val: dev健康窗cyc<3, 每机组前20%val（p0_ncm口径）
    tr_cross = tr_n = va_cross = va_n = 0
    for u in dev_u:
        m = Adev[:, 0] == u; cyc = Adev[m, 1].astype(int)
        hw = healthy_wt(cyc)
        nv = max(1, int(len(hw) * 0.2))
        va = hw[:nv]; tr = hw[nv:]
        c, n = cross_count(cyc, tr); tr_cross += c; tr_n += n
        c, n = cross_count(cyc, va); va_cross += c; va_n += n
    te_cross = te_n = 0
    for u in test_u:
        m = Atest[:, 0] == u; cyc = Atest[m, 1].astype(int)
        wt = list(range(W - 1, len(cyc), STR))
        c, n = cross_count(cyc, wt); te_cross += c; te_n += n
    f.close()
    report[ds] = {"train_cross": tr_cross, "train_n": tr_n, "val_cross": va_cross, "val_n": va_n,
                  "test_cross": te_cross, "test_n": te_n,
                  "codex_expect": {"DS04": (6, 2095, 0, 520, 337, 60037), "DS07": (6, 1600, 0, 398, 336, 47824)}[ds]}
    print(f"{ds}: train {tr_cross}/{tr_n} val {va_cross}/{va_n} test {te_cross}/{te_n} (codex {report[ds]['codex_expect']})")

# T19已抽样索引跨航班核查（HPTLPT为例，ds_u*索引）
idxp = f"{T19}/checkpoints/t19_HPTLPT_full_s42_window_indices.npz"
if os.path.exists(idxp):
    z = np.load(idxp)
    f = h5py.File(f"{AGTF}/AGTF30_HPTLPT.h5", "r"); Adev = f["A_dev"][:]
    ds_cross = ds_n = 0
    for k in z.files:
        if k.startswith("ds_u"):
            u = int(k[4:]); m = Adev[:, 0] == u; cyc = Adev[m, 1].astype(int)
            wt = z[k]
            c, n = cross_count(cyc, wt); ds_cross += c; ds_n += n
    f.close()
    report["T19_HPTLPT_downsampled"] = {"cross": ds_cross, "n": ds_n}
    print(f"T19 HPTLPT downsampled: cross {ds_cross}/{ds_n}")
report["user_exception_approved"] = False
report["note"] = "任务书line52分窗不跨机组/航班/数据分区,captain核无用户批准例外;跨航班窗违规,训练亦受影响;现版保留历史口径不重训"
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/crossflight_audit.json", "w"), ensure_ascii=False, indent=1)
print("CROSSFLIGHT_AUDIT_DONE")
