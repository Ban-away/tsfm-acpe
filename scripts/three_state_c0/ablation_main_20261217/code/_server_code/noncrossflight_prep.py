# -*- coding: utf-8 -*-
"""②不跨航班独立首轮准备（CPU,不重训不新增GPU）：修正样本数(剔跨航班窗)+训练签名+T22官方test跨航班核查。
任务书line52:分窗不跨机组/航班/数据分区。现版保留历史口径,准备合规版。"""
import h5py, numpy as np, json, os, hashlib
W = 60; STR = 60
DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set"
AGTF = "/root/autodl-tmp/data/AGTF30"
T19 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30"

def windows(cyc, noncross):
    wt = [t for t in range(W - 1, len(cyc), STR)]
    if noncross:
        wt = [t for t in wt if cyc[t - W + 1] == cyc[t]]   # 不跨航班
    return wt

def healthy(cyc, noncross):
    wt = [t for t in range(W - 1, len(cyc), STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
    if noncross:
        wt = [t for t in wt if cyc[t - W + 1] == cyc[t]]
    return wt

report = {}
for ds, fn in [("DS04", "N-CMAPSS_DS04.h5"), ("DS07", "N-CMAPSS_DS07.h5"), ("DS02", "N-CMAPSS_DS02-006.h5")]:
    f = h5py.File(f"{DATA}/{fn}", "r")
    Adev = f["A_dev"][:]; Atest = f["A_test"][:]
    dev_u = sorted(np.unique(Adev[:, 0]).astype(int).tolist())
    test_u = sorted(np.unique(Atest[:, 0]).astype(int).tolist())
    res = {}
    for nc in [False, True]:
        tr = va = te = 0
        for u in dev_u:
            cyc = Adev[Adev[:, 0] == u, 1].astype(int)
            hw = healthy(cyc, nc); nv = max(1, int(len(hw) * 0.2))
            va += len(hw[:nv]); tr += len(hw[nv:])
        for u in test_u:
            cyc = Atest[Atest[:, 0] == u, 1].astype(int)
            te += len(windows(cyc, nc))
        res["noncross" if nc else "historical"] = {"train": tr, "val": va, "test": te}
    f.close()
    report[ds] = res
    print(f"{ds}: historical {res['historical']} → noncross {res['noncross']}")

# T19 HPTLPT下采样索引剔跨航班
idxp = f"{T19}/checkpoints/t19_HPTLPT_full_s42_window_indices.npz"
if os.path.exists(idxp):
    z = np.load(idxp); f = h5py.File(f"{AGTF}/AGTF30_HPTLPT.h5", "r"); Adev = f["A_dev"][:]
    kept = tot = 0
    for k in z.files:
        if k.startswith("ds_u"):
            u = int(k[4:]); cyc = Adev[Adev[:, 0] == u, 1].astype(int)
            wt = z[k]; tot += len(wt)
            kept += int((cyc[wt - W + 1] == cyc[wt]).sum())
    f.close()
    report["T19_HPTLPT_downsampled"] = {"historical": tot, "noncross": kept, "removed_crossflight": tot - kept}
    print(f"T19 HPTLPT downsampled: {tot} → noncross {kept} (剔{tot-kept})")

# 训练签名模板（不跨航班合规版）
report["training_signature_template"] = {
    "file_sha256": "<原始h5 sha256>", "unit_flight_partition": "dev/test官方分区+窗不跨航班(cyc[wt-W+1]==cyc[wt])",
    "window_indices": "逐机组窗索引npz(可回退)", "channel_order": "14传感T24..Wf+W alt/Mach/TRA/T2",
    "normalization_hash": "strict-stats仅训练窗float64总体std+1e-6的mx/sx/mw/sw sha256",
    "code_version": "<git commit>", "seed": 42, "health_criterion": "DS02 cyc<3 / AGTF30 hs==1",
    "noncrossflight_rule": "任务书line52,无用户批准例外"}
report["note"] = "现版历史口径保留不重训;合规版剔跨航班窗;T22官方test窗跨航班见DS02 historical vs noncross test差;协议合规属恢复line52非变更,但重训需GPU待Codex发令"
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/noncrossflight_prep.json", "w"), ensure_ascii=False, indent=1)
print("NONCROSSFLIGHT_PREP_DONE")
