# -*- coding: utf-8 -*-
"""DS02 四臂 paper-5 综合分：分量分解 + FPR 项贡献审计（零算力）

问题：paper-5 的 5 个分量中含 (1−FPR)，而 FPR 由各臂自己的 val-P99 先验 θ 决定。
若各臂 θ 在测试集上的"实现 FPR"差异较大，则臂间综合分差可能部分由 FPR 项驱动，
而非判别力（F1/PR-AUC/AUC_late/Precision）驱动。本脚本把 Δ 逐项拆开。
"""
import json, os
import numpy as np

P = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项\E3_工况处理四臂\paper5_recomputed.json"
OUT = r"D:\weixw\Documents\WorkBuddy\2026-11-11-17-18-29\outputs"
COMP = ["f1", "pr_auc", "auc_late", "prec", "fpr"]


def main():
    d = json.load(open(P, encoding="utf-8"))
    agg = {}
    for arm, v in d.items():
        rs = v["runs"]
        row = {c: np.array([r[c] for r in rs], dtype=float) for c in COMP}
        row["paper5"] = np.array([r["paper5"] for r in rs], dtype=float)
        agg[arm] = row
    arms = [a for a in ("D_film", "B_corrected", "A_none", "C_binmean", "D_const", "D_shuf") if a in agg]

    print("arm            n  paper5(mean±sd)   F1      PRAUC   AUClate  Prec    FPR%   1-FPR")
    for a in arms:
        r = agg[a]
        print(f"{a:14s} {len(r['paper5'])}  {r['paper5'].mean():.4f}±{r['paper5'].std(ddof=0):.4f}  "
              f"{r['f1'].mean():.4f}  {r['pr_auc'].mean():.4f}  {r['auc_late'].mean():.4f}  "
              f"{r['prec'].mean():.4f}  {100*r['fpr'].mean():5.2f}  {1-r['fpr'].mean():.4f}")

    print("\n=== 分量对 Δ(arm − A_none) 的贡献（每项权重 1/5）===")
    base = agg["A_none"]
    hdr = f"{'arm':14s} {'Δpaper5':>9s} " + " ".join(f"{c:>9s}" for c in COMP) + "   sum_check"
    print(hdr)
    rows = []
    for a in arms:
        if a == "A_none":
            continue
        r = agg[a]
        dp = r["paper5"].mean() - base["paper5"].mean()
        contrib = {}
        for c in COMP:
            if c == "fpr":
                contrib[c] = -(r["fpr"].mean() - base["fpr"].mean()) / 5.0
            else:
                contrib[c] = (r[c].mean() - base[c].mean()) / 5.0
        s = sum(contrib.values())
        print(f"{a:14s} {dp:+9.4f} " + " ".join(f"{contrib[c]:+9.4f}" for c in COMP) + f"   {s:+.4f}")
        rows.append({"arm": a, "delta_paper5": round(float(dp), 4),
                     "contrib": {k: round(float(v), 4) for k, v in contrib.items()},
                     "sum": round(float(s), 4),
                     "fpr_contrib_share": round(float(abs(contrib["fpr"]) / sum(abs(x) for x in contrib.values())), 3)})

    print("\n=== 各臂实现 FPR（val-P99 先验 θ 在测试集）===")
    for a in arms:
        f = agg[a]["fpr"]
        print(f"  {a:14s} mean={100*f.mean():5.2f}%  sd={100*f.std(ddof=0):4.2f}pp  "
              f"range=[{100*f.min():.2f}, {100*f.max():.2f}]  → (1−FPR) 项 {1-f.mean():.4f}")

    json.dump({"arms": {a: {"n": int(len(agg[a]["paper5"])),
                            "paper5_mean": round(float(agg[a]["paper5"].mean()), 4),
                            "paper5_sd": round(float(agg[a]["paper5"].std(ddof=0)), 4),
                            "fpr_mean": round(float(agg[a]["fpr"].mean()), 4),
                            **{c: round(float(agg[a][c].mean()), 4) for c in COMP if c != "fpr"}}
                            for a in arms},
               "decomp_vs_A_none": rows,
               "note": "paper-5 = (F1 + PR-AUC + AUC_late + Precision + (1−FPR)) / 5；FPR 项由 val-P99 先验 θ 的实现值决定"},
              open(os.path.join(OUT, "verify0_e3_composite_decomp.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\nsaved -> verify0_e3_composite_decomp.json")


if __name__ == "__main__":
    main()
