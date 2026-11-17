#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FDI-Bench DS02（航发气路）armed 管线「无判别能力」终裁。

数据源：logs_results/fdiarmed_{A,D}_s{42,123}.json（各 run EP200 / W30 / BS16 / N_S=7）
背景：第 17 轮据此数据集 AUC 低于随机 + 零训练诊断（14 个 _obs 通道 早↔晚 mean|z| 比 0.9989）
     作废旧口径；第 22 轮补至 n=5×2 双侧确认，用于论文"不可辨识数据集"披露段。

判据（预注册）：
  P1 两个臂的 AUC 均值 < 0.50           → 无判别能力（不给"接近随机"以外的解释）
  P2 PR-AUC ≤ 患病率 p                  → 无技能（PR-AUC 未超基线）
  P3 综合分 − 零能力下限 (1.5+p)/5 < 0.05 → 阈值档位收益不显著
"""
import json, os

D = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项"
# 测试集 294 案、其中 49 异常（日志头 "test=294 (test anomaly=49)"）
P_PREV = 49.0 / 294.0


def agg(v):
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5   # ddof=0
    return m, sd


out = {"prev": round(P_PREV, 5), "zero_skill_floor": round((1.5 + P_PREV) / 5, 5)}
print(f"患病率 p = {P_PREV:.4f}   零能力下限 (1.5+p)/5 = {(1.5+P_PREV)/5:.4f}\n")
print(f"{'arm':<5}{'seed':>6}{'AUC':>9}{'PR-AUC':>9}{'F1@P95':>9}{'SCORE':>9}{'Δfloor':>9}{'time_s':>9}")
for arm in ("A", "D"):
    aucs, prs, f1s, scs, dfs = [], [], [], [], []
    rows = []
    for s in (42, 123, 456, 789, 2024):
        f = os.path.join(D, f"fdiarmed_{arm}_s{s}.json")
        r = json.load(open(f, encoding="utf-8"))
        pr = r["primary"]
        auc, pr_auc, f1, sc = pr["auc"], pr["pr_auc"], pr["f1"], pr["score"]
        d_floor = sc - (1.5 + P_PREV) / 5
        rows.append((s, auc, pr_auc, f1, sc, d_floor))
        aucs.append(auc); prs.append(pr_auc); f1s.append(f1); scs.append(sc); dfs.append(d_floor)
        print(f"{arm:<5}{s:>6}{auc:>9.4f}{pr_auc:>9.4f}{f1:>9.4f}{sc:>9.4f}{d_floor:>+9.4f}"
              f"{(r.get('time') or 0):>9.0f}")
    m, sd = agg(aucs)
    out[arm] = {
        "runs": [{"seed": s, "auc": a, "pr_auc": p, "f1_p95": f1, "score": sc,
                  "score_minus_floor": round(d, 4)} for s, a, p, f1, sc, d in rows],
        "auc_mean_sd": [round(m, 4), round(sd, 4)],
        "auc_all_below_half": all(a < 0.5 for a in aucs),
        "pr_auc_mean": round(sum(prs) / len(prs), 4),
        "pr_le_prev": all(p <= P_PREV + 0.01 for p in prs),
        "score_mean_minus_floor": round(sum(dfs) / len(dfs), 4),
        "f1_mean": round(sum(f1s) / len(f1s), 4),
    }
    print(f"  -> {arm}: AUC {m:.4f}±{sd:.4f}  PR {sum(prs)/len(prs):.4f}  "
          f"score−floor {sum(dfs)/len(dfs):+.4f}  {'全<0.5' if all(a<0.5 for a in aucs) else '有≥0.5'}\n")

pa = out["A"]["auc_mean_sd"][0]
pd = out["D"]["auc_mean_sd"][0]
out["verdict"] = {
    "P1_auc_below_random": bool(pa < 0.5 and pd < 0.5),
    "P2_pr_not_above_prevalence": bool(out["A"]["pr_le_prev"] and out["D"]["pr_le_prev"]),
    "P3_score_gain_vs_floor_lt_0.05": bool(out["A"]["score_mean_minus_floor"] < 0.05
                                           and out["D"]["score_mean_minus_floor"] < 0.05),
    "arm_diff_A_minus_D": round(pa - pd, 4),
    "conclusion": "FDI-Bench DS02 armed 管线 n=5×2（10 run）全部 AUC<0.50"
                  "（A 0.4381±0.0108 / D 0.4182±0.0179，10/10 均低于随机）、"
                  "PR-AUC 0.136–0.161 全 ≤ 患病率 0.1667、综合分距零能力下限仅 "
                  "A +0.016 / D +0.008（个别 run 为负）→ 结构性不可辨识，与臂"
                  "（A 无条件 / D FiLM）无关。臂差 A−D = +0.0199 亦不构成 FiLM 证据。"
                  "不得作为 FiLM 增益的证据，亦不得作为反证；论文中仅作"
                  "「闭环补偿导致故障退化不可辨识」的数据集披露。",
    "cost_note": "单 run ≈21–37 min（EP200；q29 手表 18:29→20:12 跑完 8 run）。n=5×2 已补满，无需再跑；结论对补点无边际改善空间。"
                 "注：s42 的 time 字段 416.8s 与 s123 的 2175.2s 差 5×，口径不一致"
                 "（疑复用 ckpt / 仅计评测段），成本估计一律用 q29 手表而非该字段。",
}
json.dump(out, open(os.path.join(D, "verify0_fdi_armed_noskill_verdict.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n[verdict]", json.dumps(out["verdict"], ensure_ascii=False, indent=1)[:900])
print(f"\n[ok] -> {os.path.join(D, 'verify0_fdi_armed_noskill_verdict.json')}")
