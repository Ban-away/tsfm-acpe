# -*- coding: utf-8 -*-
"""verify0_anone_provenance.py — A_none 综合分 0.8847 vs 0.8776 溯源裁决（零算力，2026-11-18）

问题：paper5_recomputed.json 给 A_none 0.8847±0.0085（基于 fixed99 重跑 json/npz），
     v14.7 台账记 A 0.8776±0.0047（orig 运行）。定位差异来源并裁决引用值。

结论（详见 verify0_anone_provenance.json）：
  1. fmix fixed99 的 A 臂 config 为 BS32/ACC2/EBS64，5/5 seed final_loss 与 orig 全不同
     → 是另一组训练运行，不是 orig checkpoint 的重评。
  2. D 臂 fixed99 与 orig config 同（BS64/ACC1）且 loss 逐位相同 → 同 checkpoint 重评，
     两处 0.9221 一致。这就是为什么"重算精确复现 D 却不复现 A"。
  3. orig 口径复算（all_scores.max_P99 + npz 池化 PR）逐位复现台账：
     A 0.8776±0.0047、D 0.9221±0.0083；s789/s2024 的 PR（0.8961/0.9094）与
     final_statistics_actual_pr.json new_seed_pr_auc 一致。
  4. 裁决：论文 A 臂主值 = 0.8776（orig BS64，与 D 同模型族）；0.8847 仅作敏感性
     参考，禁作主值、禁与其它臂配对。撤回 DS02 审计 md §5 的『暂引 0.8847』。

运行环境：本地（读实验结果镜像目录）；服务器侧同构文件在
  /root/autodl-tmp/logs_results/E3_工况处理四臂/（fixed99）与
  本地 实验结果/E3_工况处理四臂/（orig）。
"""
import json, os
import numpy as np
from sklearn.metrics import average_precision_score

ORIG = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\E3_工况处理四臂"
SEEDS = [42, 123, 456, 789, 2024]


def pr_of(npz):
    z = np.load(npz, allow_pickle=True)
    s, y = [], []
    for k in z.files:
        if k.startswith("scores_"):
            s.append(z[k])
            y.append(z["labels_" + k.split("_")[1]].astype(int))
    return float(average_precision_score(np.concatenate(y), np.concatenate(s)))


def arm_paper5_orig(arm):
    rows = []
    for s in SEEDS:
        d = json.load(open(os.path.join(ORIG, f"e3_{arm}_seed{s}.json"), encoding="utf-8"))
        m = d["all_scores"]["max_P99"]
        pr = pr_of(os.path.join(ORIG, f"raw_scores_{arm}_seed{s}.npz"))
        rows.append(dict(seed=s, f1=m["f1"], pr=pr, auc_late=m["auc_late"],
                         prec=m["prec"], fpr=m["fpr"],
                         paper5=(m["f1"] + pr + m["auc_late"] + m["prec"] + (1 - m["fpr"])) / 5))
    v = [r["paper5"] for r in rows]
    return rows, float(np.mean(v)), float(np.std(v, ddof=0))


def main():
    out = {}
    arms = {}
    for arm in ["A_none", "D_film"]:
        rows, m, sd = arm_paper5_orig(arm)
        arms[arm] = rows
        print("%s orig: %.4f±%.4f (ddof0, n=%d)" % (arm, m, sd, len(rows)))
        out[arm] = dict(mean=m, sd_ddof0=sd, per_seed=rows)
    # 配对分量分解（同模型族）
    deltas = {k: [] for k in ["f1", "pr", "auc_late", "prec", "fpr", "paper5"]}
    for ra, rd in zip(arms["A_none"], arms["D_film"]):
        assert ra["seed"] == rd["seed"]
        for k in deltas:
            deltas[k].append(rd[k] - ra[k])
    total = np.mean(deltas["paper5"])
    decomp = {k: float(np.mean(v) / 5 if k != "fpr" else -np.mean(v) / 5) for k, v in deltas.items()}
    decomp["note"] = "fpr 项 = -(ΔFPR)/5（综合分含 1-FPR）"
    decomp["delta_paper5"] = float(total)
    decomp["sd_ddof0"] = float(np.std(deltas["paper5"], ddof=0))
    out["D_minus_A_orig_decomp"] = decomp
    print("D-A (orig, 同模型族): Δpaper5 %.4f±%.4f, 分量 %s" % (total, decomp["sd_ddof0"],
          {k: round(v, 4) for k, v in decomp.items() if isinstance(v, float)}))
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify0_anone_provenance_recheck.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", dst)


if __name__ == "__main__":
    main()
