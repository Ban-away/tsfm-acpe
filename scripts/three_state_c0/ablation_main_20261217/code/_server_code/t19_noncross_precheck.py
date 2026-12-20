# -*- coding: utf-8 -*-
"""T19不跨航班修复预检（CPU）：用原始H5+旧抽样索引,先冻结原Fc val_set再各分区筛除cross-flight,
键交集逐窗自检确认无窗跨分区移动(unit14 t103619原val保持val,unit18 t180059原train保持train)。"""
import h5py, numpy as np, json, os
W = 60; STR = 60; TARGET_HEALTHY = 2142; DS_SEED = 20261220
AGTF = "/root/autodl-tmp/data/AGTF30"
T19 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30"
report = {}
for variant in ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"]:
    idxp = f"{T19}/checkpoints/t19_{variant}_full_s42_window_indices.npz"
    if not os.path.exists(idxp):
        report[variant] = "idx_missing"; continue
    z = np.load(idxp)
    f = h5py.File(f"{AGTF}/AGTF30_{variant}.h5", "r")
    Adev = f["A_dev"][:]; um = f["units"][:]
    fc_of = {int(u["unit"]): int(u["Fc"]) for u in um}
    dev_units = sorted(np.unique(Adev[:, 0]).astype(int).tolist())
    cyc_map = {u: Adev[Adev[:, 0] == u, 1].astype(int) for u in dev_units}
    # 旧抽样索引（ds_u*）
    downsampled = {u: z[f"ds_u{u}"].tolist() for u in dev_units if f"ds_u{u}" in z.files}
    f.close()
    fc_groups = {fc: [u for u in dev_units if fc_of[u] == fc] for fc in sorted(set(fc_of[u] for u in dev_units))}
    def nc_ok(u, t):
        cyc = cyc_map[u]
        return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
    val_keys = []; train_keys = []; ovk = []; otk = []
    for fc, fc_units in fc_groups.items():
        fc_hw = [(u, t) for u in fc_units for t in downsampled[u]]
        nv = max(1, int(len(fc_hw) * 0.2))
        vs = set(fc_hw[:nv]); ts = set(fc_hw[nv:])
        ovk.extend(fc_hw[:nv]); otk.extend(fc_hw[nv:])
        vs = {(u, t) for (u, t) in vs if nc_ok(u, t)}
        ts = {(u, t) for (u, t) in ts if nc_ok(u, t)}
        val_keys.extend(sorted(vs)); train_keys.extend(sorted(ts))
    vk = set(val_keys); tk = set(train_keys); ovks = set(ovk); otks = set(otk)
    no_move = (vk <= ovks) and (tk <= otks) and not (vk & otks) and not (tk & ovks)
    # 特检unit14 t103619 / unit18 t180059（HPTLPT）
    special = {}
    for (u, t) in [(14, 103619), (18, 180059)]:
        if (u, t) in ovks:
            special[f"u{u}_t{t}"] = {"orig": "val", "now": "val" if (u, t) in vk else ("train" if (u, t) in tk else "filtered")}
        elif (u, t) in otks:
            special[f"u{u}_t{t}"] = {"orig": "train", "now": "train" if (u, t) in tk else ("val" if (u, t) in vk else "filtered")}
    report[variant] = {"n_train": len(tk), "n_val": len(vk), "no_cross_partition_move": no_move,
                       "val_into_orig_train": sorted(vk & otks)[:5], "train_into_orig_val": sorted(tk & ovks)[:5],
                       "special_keys": special}
    print(f"{variant}: train={len(tk)} val={len(vk)} no_move={no_move} special={special}")
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/t19_noncross_precheck.json", "w"), ensure_ascii=False, indent=1)
print("T19_NONCROSS_PRECHECK_DONE")
