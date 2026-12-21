# -*- coding: utf-8 -*-
"""T33 MUSE留负荷CPU预检（复用现有12份npz逐点残差，不启动GPU/不重训）。
按T33_预注册_20261221.md固定协议：7负荷留一7折，quasi-healthy参考档（最轻退化），
其余6负荷参考点P99标定阈值，评估留出负荷检出率/跨负荷quasi-healthy超阈率。
数据核查：7负荷×40退化、单位转换/通道对齐/健康基线、无纯健康点、真实量纲/残差异常。
"""
import os, sys, io, json
import numpy as np, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.dirname(os.path.dirname(BASE))  # 实验结果
MUSE = os.path.join(RES, "主配置消融_20261217", "T20_MUSE", "raw_scores")
OUT = BASE  # T33_MUSE留负荷
os.makedirs(OUT, exist_ok=True)
CONDS = ["0_CF", "1_TF", "2_TE", "3_CFTF", "4_CFTE"]
LOADS = [70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0]
SEEDS = [42, 123]
MAP = {"T2": "T24", "T3": "T30", "T4": "T48", "P2": "P2"}

def severity(cond, z):
    sg_c, sh_c, sg_t, sh_t = z["deg_sigmaG_c"], z["deg_sigmaH_c"], z["deg_sigmaG_T"], z["deg_sigmaH_T"]
    if cond == "0_CF":
        return np.maximum(1 - sg_c, 1 - sh_c)
    if cond == "1_TF":
        return np.maximum(1 - sg_t, 1 - sh_t)
    if cond == "2_TE":
        return np.maximum(np.abs(sg_t - 1), np.abs(sh_t - 1))
    return np.maximum.reduce([1 - sg_c, 1 - sh_c, np.abs(sg_t - 1), np.abs(sh_t - 1)])

# ---- 数据核查 ----
data_check = {"conditions": {}, "channel_map": MAP, "fill": "10通道健康基线mx",
              "unit_convert": "T℃→°R(*1.8+273.15), P Kpa→psia(*0.145038)",
              "window": "离散稳态点复制60采样构窗,不拼滑窗", "cond_proxy": "负荷P→TRA代理,alt/Mach/T2填健康基线mw",
              "model": "冻结P1-A DS02 full s42/s123(从未MUSE训练)"}
for cond in CONDS:
    z = np.load(os.path.join(MUSE, "t20_%s_s42.npz" % cond))
    sev = severity(cond, z)
    loads = z["load"]
    pure_healthy = int(((z["deg_sigmaG_c"] == 1) & (z["deg_sigmaH_c"] == 1) &
                        (z["deg_sigmaG_T"] == 1) & (z["deg_sigmaH_T"] == 1)).sum())
    min_sev = float(sev.min())
    ref_mask = sev == min_sev
    data_check["conditions"][cond] = {
        "n_points": int(len(loads)), "loads": sorted(set(loads.tolist())),
        "points_per_load": {str(int(L)): int((loads == L).sum()) for L in LOADS},
        "severity_min": min_sev, "severity_max": float(sev.max()),
        "pure_healthy_points": pure_healthy,
        "quasi_healthy_ref_points": int(ref_mask.sum()),
        "ref_points_per_load": {str(int(L)): int((ref_mask & (loads == L)).sum()) for L in LOADS},
        "residual_mean": float(z["max_residual"].mean()), "residual_max": float(z["max_residual"].max()),
        "deg_ranges": {k: [float(z[k].min()), float(z[k].max())] for k in
                       ["deg_sigmaG_c", "deg_sigmaH_c", "deg_sigmaG_T", "deg_sigmaH_T"]}}
for s in SEEDS:
    z = np.load(os.path.join(MUSE, "t20_real_s%d.npz" % s))
    data_check["real_s%d" % s] = {"n_sampled": int(len(z["max_residual"])),
                                  "load_range": [float(z["load"].min()), float(z["load"].max())],
                                  "residual_mean": float(z["max_residual"].mean()),
                                  "residual_std": float(z["max_residual"].std()),
                                  "note": "真实负荷归一化0-1(与仿真70-100量纲不同);残差量级~7633远超仿真<6.4→跨域失配主导;无退化标签/纯健康参照,不参与留负荷7折"}
data_check["key_findings"] = [
    "五仿真工况均无纯健康点(sigma全≠1)→quasi-healthy参考为最轻退化档,非纯健康",
    "真实残差均值~7633(仿真<6.4)+负荷量纲不一致→真实仅稳定性描述,禁检出主张",
    "冻结P1-A跨域+负荷泛化双重外推,通道对齐近似,非独立盲测"]
json.dump(data_check, open(os.path.join(OUT, "t33_data_check.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ---- 留负荷7折CPU预检 ----
rows = []
for cond in CONDS:
    for s in SEEDS:
        z = np.load(os.path.join(MUSE, "t20_%s_s%d.npz" % (cond, s)))
        sev = severity(cond, z); loads = z["load"]; res = z["max_residual"]
        min_sev = float(sev.min()); ref = sev == min_sev
        for L in LOADS:
            held = loads == L
            calib = ref & ~held                  # 其余6负荷quasi-healthy参考
            thr = float(np.percentile(res[calib], 99, method="linear"))
            thr_max = float(res[calib].max())
            held_deg = held & (sev > min_sev)    # 留出负荷退化点
            held_ref = held & ref                # 留出负荷quasi-healthy参考
            det = float((res[held_deg] > thr).mean()) if held_deg.sum() else None
            fa = float((res[held_ref] > thr).mean()) if held_ref.sum() else None
            det_max = float((res[held_deg] > thr_max).mean()) if held_deg.sum() else None
            fa_max = float((res[held_ref] > thr_max).mean()) if held_ref.sum() else None
            rows.append({"condition": cond, "seed": s, "held_out_load": L,
                         "n_calib_ref": int(calib.sum()), "threshold_p99": thr, "threshold_max": thr_max,
                         "n_held_deg": int(held_deg.sum()), "n_held_ref": int(held_ref.sum()),
                         "detection_rate_p99": det, "cross_load_ref_exceed_p99": fa,
                         "detection_rate_max": det_max, "cross_load_ref_exceed_max": fa_max})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "t33_leave_load_out.csv"), index=False, encoding="utf-8-sig")
summ = {}
for cond in CONDS:
    for s in SEEDS:
        sub = df[(df.condition == cond) & (df.seed == s)]
        summ["%s_s%d" % (cond, s)] = {
            "mean_detection_p99": float(sub.detection_rate_p99.mean()),
            "mean_cross_load_ref_exceed_p99": float(sub.cross_load_ref_exceed_p99.mean()),
            "mean_threshold_p99": float(sub.threshold_p99.mean()),
            "folds": len(sub)}
json.dump({"summary_7fold_mean": summ,
           "note": "CPU预检,复用12份npz;quasi-healthy参考非纯健康;跨负荷超阈率非纯健康FA;双重外推非盲测;描述性不做显著性概括"},
          open(os.path.join(OUT, "t33_summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("data_check conditions:", list(data_check["conditions"].keys()))
print("pure_healthy per cond:", {c: data_check["conditions"][c]["pure_healthy_points"] for c in CONDS})
print("leave-load-out rows:", len(df))
for k, v in summ.items():
    print("  %s det_p99=%.3f ref_exceed_p99=%.3f thr=%.4f" % (k, v["mean_detection_p99"], v["mean_cross_load_ref_exceed_p99"], v["mean_threshold_p99"]))
print("DONE")
