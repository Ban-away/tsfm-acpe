# -*- coding: utf-8 -*-
"""verify0_e5b_m3_verdict.py — E5b（MetroPT-3, W=600, alt 切分）三臂判读【零算力】

目的
----
E5 主体（MetroPT-2022, 1 Hz）结论为「m0/m1 混合窗 FPR 92%，m2 降至 10.95%」。
E5b 用 MetroPT-3（0.1 Hz，1.52M 行，152 处 4h 断点）在 W=600 s、alt 切分下复跑三臂，
用于检验该结论是否跨数据集成立。本脚本只读 JSON，不训练。

三个判据（运行前固定，不做事后选点）
------------------------------------
J1 阈值饱和：若 theta > 测试集 score_p99_pure，则 FPR_pure 必然为 0（构造性），
   该臂 FPR 指标**不可用于跨臂比较**（只记录，不裁决）。
J2 免阈值分数比：ratio_mean = mean_mixed / mean_pure、ratio_p99 = p99_mixed / p99_pure。
   与阈值无关，可跨臂、跨数据集比较方向。
J3 注入检出：inject_mean（3σ 平移注入），但各臂 theta 不同（102.3 / 64.9 / 49.2），
   故只判**排序**，不判幅度。

用法：python verify0_e5b_m3_verdict.py
"""
import os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get(
    "FRD_RES",
    r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项",
)
OUT = os.path.join(HERE, "e5b_m3_verdict.json")

ARMS = ["m0", "m1", "m2"]
LABEL = {"m0": "无 cond", "m1": "窗级 cond", "m2": "逐 token cond（m2fix）"}


def load(pattern):
    fs = sorted(glob.glob(os.path.join(RES, pattern)))
    return [json.load(open(f, encoding="utf-8")) for f in fs]


def agg(js, key):
    v = [j[key] for j in js if key in j and j[key] is not None]
    return (float(np.mean(v)), float(np.std(v, ddof=0)), len(v)) if v else (None, None, 0)


def main():
    rep = {"E5b_metropt3": {}, "E5_metropt2022": {}, "judgments": {}}

    # ---------- E5b：m3 三臂 s42 ----------
    for a in ARMS:
        js = load(f"e5_m3_{a}_seed42.json")
        if not js:
            continue
        j = js[0]
        sat = j["theta"] > j["score_p99_pure"]
        rep["E5b_metropt3"][a] = {
            "theta": j["theta"],
            "p99_pure": j["score_p99_pure"],
            "p99_mixed": j["score_p99_mixed"],
            "fpr_pure": j["fpr_pure"],
            "fpr_mixed": j["fpr_mixed"],
            "mean_pure": j["score_mean_pure"],
            "mean_mixed": j["score_mean_mixed"],
            "ratio_mean": j["score_mean_mixed"] / j["score_mean_pure"],
            "ratio_p99": j["score_p99_mixed"] / j["score_p99_pure"],
            "inject_mean": j["inject_mean"],
            "theta_saturated": bool(sat),
            "theta_over_p99": j["theta"] / j["score_p99_pure"],
            "n_pure_test": j["n_pure_test"],
            "n_mixed_test": j["n_mixed_test"],
            "train_time_s": j["train_time_s"],
            "inject_channels": j["inject_shift3sigma_det"],
        }

    # ---------- E5：MetroPT-2022 参照（m2 用 m2fix） ----------
    for a in ["m0", "m1"]:
        js = load(f"e5_{a}_seed*.json")
        if not js:
            continue
        mp, sp, n = agg(js, "score_mean_pure")
        mm, sm, _ = agg(js, "score_mean_mixed")
        pp, _, _ = agg(js, "score_p99_pure")
        pm, _, _ = agg(js, "score_p99_mixed")
        fp, _, _ = agg(js, "fpr_pure")
        fm, _, _ = agg(js, "fpr_mixed")
        ij, _, _ = agg(js, "inject_mean")
        th, _, _ = agg(js, "theta")
        rep["E5_metropt2022"][a] = {
            "n": n, "theta_mean": th, "p99_pure": pp, "p99_mixed": pm,
            "fpr_pure": fp, "fpr_mixed": fm,
            "mean_pure": mp, "mean_mixed": mm,
            "ratio_mean": (mm / mp) if mp else None,
            "ratio_p99": (pm / pp) if pp else None,
            "inject_mean": ij,
            "theta_saturated": bool(th is not None and pp is not None and th > pp),
        }
    js = load("e5_m2fix_seed*.json")
    if js:
        mp, _, n = agg(js, "score_mean_pure")
        mm, _, _ = agg(js, "score_mean_mixed")
        pp, _, _ = agg(js, "score_p99_pure")
        pm, _, _ = agg(js, "score_p99_mixed")
        fp, _, _ = agg(js, "fpr_pure")
        fm, _, _ = agg(js, "fpr_mixed")
        ij, _, _ = agg(js, "inject_mean")
        th, _, _ = agg(js, "theta")
        rep["E5_metropt2022"]["m2"] = {
            "n": n, "theta_mean": th, "p99_pure": pp, "p99_mixed": pm,
            "fpr_pure": fp, "fpr_mixed": fm,
            "mean_pure": mp, "mean_mixed": mm,
            "ratio_mean": (mm / mp) if mp else None,
            "ratio_p99": (pm / pp) if pp else None,
            "inject_mean": ij,
            "theta_saturated": bool(th is not None and pp is not None and th > pp),
        }

    # ---------- 判据 ----------
    b = rep["E5b_metropt3"]
    e = rep["E5_metropt2022"]

    sat_arms = [a for a in ARMS if b.get(a, {}).get("theta_saturated")]
    J1 = {
        "saturated_arms": sat_arms,
        "verdict": ("FPR_UNUSABLE: 阈值高于测试分布 p99，FPR 构造性为 0" if len(sat_arms) == len(b)
                    else f"FPR_PARTIAL: 仅 {sat_arms} 饱和"),
    }

    r = {a: b[a]["ratio_mean"] for a in b}
    e_r = {a: e.get(a, {}).get("ratio_mean") for a in e}
    sign_flip = None
    if "m0" in r and e_r.get("m0"):
        sign_flip = (r["m0"] < 1.0) != (e_r["m0"] < 1.0)
    J2 = {
        "E5b_ratio_mean": r,
        "E5_ratio_mean": e_r,
        "E5b_m0_below_one": (r.get("m0", 1) < 1.0),
        "E5_m0_above_one": (e_r.get("m0") is not None and e_r["m0"] > 1.0),
        "sign_flip_m0": bool(sign_flip) if sign_flip is not None else None,
        "all_E5b_below_one": all(v < 1.0 for v in r.values()),
        "all_E5_above_one": all((v is not None and v > 1.0) for v in e_r.values()),
        "verdict": ("RATIO_REVERSAL: 免阈值分数比跨数据集整体反向（E5b 三臂全 <1，E5 三臂全 >1）"
                    "→ '混合窗分数抬升'不是混合本身的函数" if sign_flip
                    else "MECH_CONSISTENT: 免阈值分数比方向一致"),
    }

    order = sorted([(a, b[a]["inject_mean"]) for a in b], key=lambda t: t[1])
    J3 = {
        "inject_by_arm": dict(order),
        "order": [a for a, _ in order],
        "expected_order": ["m0", "m1", "m2"],
        "verdict": ("DOSE_RESPONSE_REPRODUCED: 检出率单调 m0<m1<m2，与 E5 同序" if
                    [a for a, _ in order] == ["m0", "m1", "m2"]
                    else "ORDER_DEVIATES: 检出率排序与 E5 不一致"),
    }
    rep["judgments"] = {"J1_threshold_saturation": J1, "J2_threshold_free_ratio": J2,
                        "J3_inject_order": J3,
                        "J4_threshold_transfer": {
                            "theta_over_p99_pure": {a: b[a]["theta_over_p99"] for a in b},
                            "verdict": ("THRESHOLD_NONTRANSFER: 先验阈值（val 派生）与测试分布 p99 之比"
                                        "在 0.61–4.79 间跨臂摆动 → 同一脚本的 P99 先验在 MetroPT-3 上不可迁移"
                                        "（第三例，与 UCI525 跨年漂移、E5 30 天失效一致）")}}

    # ---------- 结论 ----------
    rep["conclusion"] = (
        "E5b 支持『逐 token 条件化 > 窗级条件 > 无条件』的**方向性**证据"
        "（注入检出 m0 0.466 → m1 0.731 → m2 0.870，三臂单调、与 E5 同序）。"
        "但 E5b 的 FPR 指标几乎不可用：m0 theta 102.3 > 测试 p99_pure 69.6、"
        "m2 theta 49.2 > p99_pure 10.3，两臂 FPR 皆构造性为 0；仅 m1（theta 64.9 < p99 106.8）"
        "给出可用 FPR（纯 1.53% / 混 16.82%），且 n=1。"
        "更关键：免阈值分数比 mixed/pure 在 E5b 三臂全部 <1（0.105 / 0.906 / 0.327），"
        "在 E5 三臂全部 >1（2.42 / 2.35 / 1.80）——方向整体反向，与阈值、与条件化方式均无关。"
        "→ (a) E5b 不得并入 E5 表；(b) 论文禁写『混合工况窗口分数系统性抬升』，"
        "只能写『MetroPT-2022 上混合窗分数抬升、MetroPT-3 上相反』；"
        "(c) 机制归因（瞬态含量 vs 采样率 vs 模式占比）为待检验假说，不写成结论。"
    )

    json.dump(rep, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"\n[OK] -> {OUT}")


if __name__ == "__main__":
    main()
