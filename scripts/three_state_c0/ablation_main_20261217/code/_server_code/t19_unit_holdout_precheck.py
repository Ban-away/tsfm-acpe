# -*- coding: utf-8 -*-
"""⑤T19整机留出独立复核预检（CPU,不擅改协议）：每Fc按原顺序留前3台整机做验证机组,
Fc1留5/8/14,Fc2留6/15/18,Fc3留7/13/16。冻结原抽样不补抽,noncross滤除。核样本数应1669/457。
对比现窗口级切分(机组交集违背隔离)。准备修正版机组名单/样本数供独立复核。"""
import h5py, numpy as np, json, os
W = 60
AGTF = "/root/autodl-tmp/data/AGTF30"
T19 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30"
HOLDOUT = {1: [5, 8, 14], 2: [6, 15, 18], 3: [7, 13, 16]}
report = {}
for variant in ["HPTLPT"]:
    idxp = f"{T19}/checkpoints/t19_{variant}_full_s42_window_indices.npz"
    z = np.load(idxp)
    f = h5py.File(f"{AGTF}/AGTF30_{variant}.h5", "r")
    Adev = f["A_dev"][:]; um = f["units"][:]
    fc_of = {int(u["unit"]): int(u["Fc"]) for u in um}
    dev_units = sorted(np.unique(Adev[:, 0]).astype(int).tolist())
    cyc_map = {u: Adev[Adev[:, 0] == u, 1].astype(int) for u in dev_units}
    f.close()
    downsampled = {u: z[f"ds_u{u}"].tolist() for u in dev_units if f"ds_u{u}" in z.files}
    holdout_units = sorted([u for fc in HOLDOUT for u in HOLDOUT[fc]])
    train_units = [u for u in dev_units if u not in holdout_units]
    def nc_ok(u, t):
        cyc = cyc_map[u]
        return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
    # 整机留出：holdout机组窗全归val,其余全归train,冻结原抽样不补抽,各自noncross滤除
    val_keys = [(u, t) for u in holdout_units for t in downsampled.get(u, []) if nc_ok(u, t)]
    train_keys = [(u, t) for u in train_units for t in downsampled.get(u, []) if nc_ok(u, t)]
    # 现窗口级切分机组交集（对比）
    fc_groups = {fc: [u for u in dev_units if fc_of[u] == fc] for fc in sorted(set(fc_of.values()))}
    win_val_units = set(); win_train_units = set()
    for fc, fc_units in fc_groups.items():
        fc_hw = [(u, t) for u in fc_units for t in downsampled.get(u, [])]
        nv = max(1, int(len(fc_hw) * 0.2))
        win_val_units.update(u for u, t in fc_hw[:nv]); win_train_units.update(u for u, t in fc_hw[nv:])
    intersect = sorted(win_val_units & win_train_units)
    report[variant] = {
        "holdout_units_by_Fc": HOLDOUT, "holdout_units": holdout_units, "train_units": train_units,
        "unit_holdout_noncross_counts": {"train": len(train_keys), "val": len(val_keys)},
        "expected": {"train": 1669, "val": 457},
        "match_expected": (len(train_keys), len(val_keys)) == (1669, 457),
        "current_window_split_unit_intersection": intersect,
        "current_window_split_violates_unit_isolation": len(intersect) > 0,
        "note": "整机留出修正版冻结原抽样不补抽;现窗口级切分u14/16/18交集违背机组隔离;保留原组作窗口敏感性,修正版独立目录待Codex核定协议"}
    print(f"{variant}: unit_holdout train={len(train_keys)} val={len(val_keys)} expected1669/457 match={(len(train_keys),len(val_keys))==(1669,457)}")
    print(f"  holdout={holdout_units} current_window_intersect={intersect}")
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/t19_unit_holdout_precheck.json", "w"), ensure_ascii=False, indent=1)
print("T19_UNIT_HOLDOUT_PRECHECK_DONE")
