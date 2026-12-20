# -*- coding: utf-8 -*-
"""② t18尺度统计核验：按实际5台H5+dropped_t复算，尺度仍含留出区采样点（全行协议）。
与G6尺度排除口径不同，差异不能单独归因。交integrator标注口径差异。"""
import h5py, numpy as np, json, sys
sys.path.insert(0, "/root/autodl-tmp/code/src")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.windowing import window_ends
DATA = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
T18 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise"
SPEC = json.load(open("/root/autodl-tmp/logs_results/g6_condition_audit/g6_splits.json"))
W = 60; STR = 60; N_W = 4
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DATA, "data.dataset": "DS02"})
ad = get_adapter(cfg)
tu = [2, 5, 10, 16, 18]
units = {u: ad.load_unit(u) for u in tu}

def in_region(alt, mach, G):
    r = SPEC["groups"][G]["region"]
    if G == "INTERP":
        return (alt >= r["alt_lo"]) & (alt < r["alt_hi"]) & (mach >= r["mach_lo"]) & (mach < r["mach_hi"])
    return alt >= r["alt_lo"]

report = {}
for grp, G in [("interp", "INTERP"), ("extrap", "EXTRAP")]:
    ps = json.load(open(f"{T18}/per_seed/t18_{grp}_full_s42.json"))
    dropped_t = ps["pointwise_drop"]["dropped_t"]
    total_rows = 0; region_rows_remaining = 0; total_region_rows = 0; dropped_rows = 0
    for u in tu:
        ud = units[u]; X, Wm = ud["X"], ud["W"][:, :N_W]
        n = len(X)
        rm_drop = np.zeros(n, bool)
        for t in dropped_t[str(u)]:
            rm_drop[t - W + 1:t + 1] = True
        reg = in_region(Wm[:, 0], Wm[:, 1], G)
        scale_mask = ~rm_drop   # 尺度=全行剔被删窗行
        total_rows += int(scale_mask.sum())
        region_rows_remaining += int((reg & scale_mask).sum())
        total_region_rows += int(reg.sum())
        dropped_rows += int(rm_drop.sum())
    report[G] = {"total_scale_rows": total_rows, "region_rows_remaining_in_scale": region_rows_remaining,
                 "total_region_rows": total_region_rows, "dropped_window_rows": dropped_rows,
                 "codex_expect": {"INTERP": (206897, 4487547), "EXTRAP": (492677, 4473927)}[G],
                 "match_codex": (region_rows_remaining, total_rows) == {"INTERP": (206897, 4487547), "EXTRAP": (492677, 4473927)}[G],
                 "note": "尺度仍含留出区采样点（全行协议，被删健康窗之外的区域行仍在尺度）；不可称全流程未见；与G6区域行排除口径不同"}
    print(G, report[G])
json.dump(report, open(f"{T18}/summary/t18_scale_verification.json", "w"), ensure_ascii=False, indent=1)
print("T18_SCALE_VERIFY_DONE")
