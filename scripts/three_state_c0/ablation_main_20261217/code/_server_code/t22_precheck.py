# -*- coding: utf-8 -*-
"""t22 N2 冻结迁移预检：核8子集传感位置/工况/单位/采样率与DS02兼容性（CPU）。
DS02冻结权重迁移前提：通道物理对齐。不兼容→停止该子集（如实记录）。"""
import h5py, numpy as np, os, json
D = "/root/autodl-tmp/data/N-CMAPSS/data_set"
DS02 = "N-CMAPSS_DS02-006.h5"
SUBSETS = ["DS01-005", "DS03-012", "DS04", "DS05", "DS06", "DS07", "DS08a-009", "DS08c-008"]

def names(f, k):
    if k not in f:
        return None
    return [x.decode() if isinstance(x, bytes) else str(x) for x in f[k][:]]

with h5py.File(os.path.join(D, DS02), "r") as f:
    ref_s = names(f, "X_s_var"); ref_w = names(f, "W_var")
    ref_ns = f["X_s_dev"].shape[1]
print("DS02 sensors:", ref_s)
print("DS02 W:", ref_w)
report = {"DS02": {"sensors": ref_s, "W": ref_w}}
for sub in SUBSETS:
    p = os.path.join(D, f"N-CMAPSS_{sub}.h5")
    if not os.path.exists(p):
        report[sub] = {"exists": False}; continue
    with h5py.File(p, "r") as f:
        s = names(f, "X_s_var"); w = names(f, "W_var")
        keys = list(f.keys())
        ns = f["X_s_dev"].shape[1] if "X_s_dev" in f else None
        ndev = f["A_dev"].shape[0] if "A_dev" in f else None
        ntest = f["A_test"].shape[0] if "A_test" in f else None
        udev = sorted(np.unique(f["A_dev"][:, 0]).astype(int).tolist()) if "A_dev" in f else None
        # 通道对齐：DS02传感名是否子集/同序
        same_order = (s == ref_s)
        common = [x for x in ref_s if x in (s or [])]
        report[sub] = {"exists": True, "sensors": s, "W": w, "n_sensors": ns,
                       "n_dev_rows": ndev, "n_test_rows": ntest, "dev_units": udev,
                       "same_sensor_order_as_DS02": same_order,
                       "common_sensors_with_DS02": common,
                       "n_common": len(common),
                       "W_same": (w == ref_w)}
    print(f"{sub}: ns={ns} same_order={same_order} n_common={len(common)} W_same={w==ref_w} units={udev}")
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/t22_precheck.json", "w"), ensure_ascii=False, indent=1)
print("T22_PRECHECK_DONE")
