# -*- coding: utf-8 -*-
"""②T22八目标cal跨窗+T19五变体train/cal跨窗计数（CPU,按原始A cycle）。"""
import h5py, numpy as np, json, os
W = 60
DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set"
AGTF = "/root/autodl-tmp/data/AGTF30"
T22 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T22_transfer"
T19 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30"
FILES = {"DS01": "N-CMAPSS_DS01-005.h5", "DS03": "N-CMAPSS_DS03-012.h5", "DS04": "N-CMAPSS_DS04.h5",
         "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5", "DS07": "N-CMAPSS_DS07.h5",
         "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
def cmap(A):
    return {int(u): A[A[:, 0] == u, 1].astype(int) for u in np.unique(A[:, 0]).astype(int)}
def cross(cm, units, wt):
    c = 0
    for u, t in zip(units, wt):
        cyc = cm[int(u)]
        if cyc[t - W + 1] != cyc[t]:
            c += 1
    return c
report = {"T22_cal": {}}
for ds, fn in FILES.items():
    npzp = f"{T22}/raw_scores/t22_s42_{ds}.npz"
    if not os.path.exists(npzp):
        report["T22_cal"][ds] = "npz_missing"; continue
    z = np.load(npzp)
    f = h5py.File(f"{DATA}/{fn}", "r"); cm = cmap(f["A_dev"][:]); f.close()
    ncal = len(z["cal_wt"]); nc = cross(cm, z["cal_units"], z["cal_wt"])
    report["T22_cal"][ds] = {"cal_n": ncal, "cal_cross": nc}
    print(f"T22 {ds} cal: {nc}/{ncal} cross")
# T19五变体train/cal跨窗（用window_indices ds_u* + full索引）
report["T19"] = {}
for v in ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"]:
    idxp = f"{T19}/checkpoints/t19_{v}_full_s42_window_indices.npz"
    if not os.path.exists(idxp):
        report["T19"][v] = "idx_missing"; continue
    z = np.load(idxp)
    f = h5py.File(f"{AGTF}/AGTF30_{v}.h5", "r"); cm = cmap(f["A_dev"][:]); f.close()
    ds_n = ds_c = full_n = full_c = 0
    for k in z.files:
        u = int(k.split("_u")[1]); cyc = cm[u]; wt = z[k]
        cc = int((cyc[wt - W + 1] != cyc[wt]).sum())
        if k.startswith("ds_u"):
            ds_n += len(wt); ds_c += cc
        elif k.startswith("full_u"):
            full_n += len(wt); full_c += cc
    report["T19"][v] = {"downsampled_n": ds_n, "downsampled_cross": ds_c, "full_n": full_n, "full_cross": full_c}
    print(f"T19 {v}: downsampled {ds_c}/{ds_n} full {full_c}/{full_n} cross")
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/t22_t19_crosscount.json", "w"), ensure_ascii=False, indent=1)
print("T22_T19_CROSSCOUNT_DONE")
