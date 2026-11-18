# -*- coding: utf-8 -*-
"""E5 混合窗惩罚的【阈值无关】复核（零算力，仅读本地 npz）

背景
----
此前 E5 三臂（m0 无 cond / m1 窗级 cond / m2 逐 token cond）的「混合窗惩罚」
均以阈值族（P90/P95/P99）表述：混合窗 FPR 92.57% / 92.20% / 10.95%。
该口径存在「选点规则伪影」的质疑空间（虽已用三档验证）。

本脚本改用两个完全不依赖阈值的量：
  A_shift = AUC(s_mixed > s_pure)     —— 分布可分离度（0.5=无位移，1=完全分离）
  d_Cliff = 2*A_shift - 1             —— Cliff's delta（效应量，-1..1）
并给出：
  (a) 纯窗 FPR 从 1% 扫到 99%（9 档）时的混合窗 FPR —— 惩罚随阈值档位的完整形状
  (b) 混合窗按纯度分箱后的组内 A_shift —— 惩罚是否随纯度单调（剂量-反应）或尾箱型

数据
----
E5 (MetroPT-2022)：e5_sd_m{0,1,2}_s42.npz，s_te_pure(9050) / s_te_mixed(26591)
E5b (MetroPT-3)  ：verify0_e5b_m2_diag_m2_s{123,456}_scores.npz，s_p(652) / s_m(7749)
  注意：E5b 的 pure/mixed 与运行模式高度列线（state-1 占比 0.005 vs 0.852），
        A_shift 只是「模式差 + 混合差」的合并量，不得作为机制证据，仅作一致性参照。
"""
import json
import os

import numpy as np

BASE = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项"
OUT = r"D:\weixw\Documents\WorkBuddy\2026-11-11-17-18-29\outputs"
FPR_GRID = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def auc_shift(pos, neg):
    """AUC 使 pos(mixed) 分数更高为正方向。秩和法，含并列平均秩。"""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    n1, n0 = pos.size, neg.size
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size, dtype=np.float64)
    sv = allv[order]
    i = 0
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    r1 = ranks[:n1].sum()
    u = r1 - n1 * (n1 + 1) / 2.0
    return u / (n1 * n0)


def fpr_grid(pure, mixed, grid=FPR_GRID):
    rows = []
    for q in grid:
        th = np.quantile(pure, q)
        fp = float((pure > th).mean())
        fm = float((mixed > th).mean())
        rows.append({"pure_q": q, "theta": float(th),
                     "fpr_pure": fp, "fpr_mixed": fm,
                     "gap_pp": 100.0 * (fm - fp)})
    return rows


def purity_strat(pure, mixed, purity, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (purity >= lo) & (purity < hi)
        if m.sum() < 50:
            out.append({"bin": [lo, hi], "n": int(m.sum()), "A_shift": None})
            continue
        a = auc_shift(mixed[m], pure)
        out.append({"bin": [lo, hi], "n": int(m.sum()),
                    "A_shift": round(float(a), 4),
                    "delta": round(float(2 * a - 1), 4),
                    "mean_ratio": round(float(mixed[m].mean() / pure.mean()), 4)})
    return out


def run_arm(tag, pure, mixed, purity):
    a = auc_shift(mixed, pure)
    d = 2 * a - 1
    res = {
        "tag": tag,
        "n_pure": int(pure.size), "n_mixed": int(mixed.size),
        "A_shift": round(float(a), 4),
        "cliff_delta": round(float(d), 4),
        "mean_ratio": round(float(mixed.mean() / pure.mean()), 4),
        "median_ratio": round(float(np.median(mixed) / np.median(pure)), 4),
        "fpr_grid": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                     for r in fpr_grid(pure, mixed)],
    }
    if purity is not None:
        qs = np.quantile(purity, [0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1.0])
        edges = sorted(set(np.round(qs, 4).tolist()))
        if len(edges) >= 3:
            res["purity_strata"] = purity_strat(pure, mixed, purity, edges)
    return res


def main():
    arms = {}
    for arm in ("m0", "m1", "m2"):
        p = os.path.join(BASE, f"e5_sd_{arm}_s42.npz")
        if not os.path.exists(p):
            print("MISSING", p)
            continue
        z = np.load(p, allow_pickle=True)
        arms[arm] = run_arm(f"E5/{arm}/s42", z["s_te_pure"], z["s_te_mixed"],
                            z["purity_te_mixed"])

    e5b = {}
    for seed in ("123", "456"):
        p = os.path.join(BASE, f"verify0_e5b_m2_diag_m2_s{seed}_scores.npz")
        if not os.path.exists(p):
            print("MISSING", p)
            continue
        z = np.load(p, allow_pickle=True)
        e5b[seed] = run_arm(f"E5b/m2/s{seed}", z["s_p"], z["s_m"], None)

    # 裁决
    verdict = {}
    if {"m0", "m1", "m2"} <= set(arms):
        a0, a1, a2 = (arms[k]["A_shift"] for k in ("m0", "m1", "m2"))
        # m2 是否显著低于 m0/m1：以 0.5(无位移) 为界 + 排序
        verdict = {
            "A_shift_m0_m1_m2": [a0, a1, a2],
            "order_ok": bool(a2 < min(a0, a1)),
            "m0_m1_gap": round(float(a0 - a1), 4),
            "m2_vs_min_m0m1_gap": round(float(a2 - min(a0, a1)), 4),
            "m2_above_chance": bool(a2 > 0.5),
            "fpr_grid_monotone_m2": None,
        }
        g = [r["gap_pp"] for r in arms["m2"]["fpr_grid"]]
        verdict["fpr_grid_monotone_m2"] = bool(all(x <= y + 1e-9 for x, y in zip(g, g[1:])))
        verdict["fpr_grid_gap_m2"] = [round(x, 2) for x in g]
        verdict["verdict"] = ("THRESHOLD_FREE_CONFIRM" if verdict["order_ok"]
                              else "THRESHOLD_FREE_INCONSISTENT")

    out = {"meta": {"fpr_grid": FPR_GRID,
                    "note": "A_shift=AUC(mixed>pure)，0.5=无位移；Cliff's delta=2A-1",
                    "E5b_caveat": "E5b pure/mixed 与运行模式列线（state-1 0.005 vs 0.852），仅一致性参照"},
           "E5": arms, "E5b": e5b, "verdict": verdict}
    path = os.path.join(OUT, "verify0_e5_mixed_shift_thresholdfree.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("== A_shift (E5, MetroPT-2022, s42) ==")
    for k, v in arms.items():
        print(f"  {k}: A={v['A_shift']:.4f} delta={v['cliff_delta']:+.4f} "
              f"mean_ratio={v['mean_ratio']:.3f} median_ratio={v['median_ratio']:.3f}")
    print("\n== FPR 扫描（纯窗 FPR -> 混合窗 FPR，%）==")
    print("  q     " + "  ".join(f"{a:>12s}" for a in arms))
    for i, q in enumerate(FPR_GRID):
        row = "  ".join(f"{arms[a]['fpr_grid'][i]['fpr_pure']*100:5.1f}/{arms[a]['fpr_grid'][i]['fpr_mixed']*100:5.1f}"
                        for a in arms)
        print(f"  {q:4.2f}  {row}")
    print("\n== 混合窗纯度分层 A_shift ==")
    for a in arms:
        st = arms[a].get("purity_strata", [])
        print(f"  {a}: " + " | ".join(f"[{s['bin'][0]:.3f},{s['bin'][1]:.3f}) n={s['n']} A={s['A_shift']}" for s in st))
    if e5b:
        print("\n== E5b m2（含模式列线，仅参照）==")
        for k, v in e5b.items():
            print(f"  s{k}: A={v['A_shift']:.4f} mean_ratio={v['mean_ratio']:.3f}")
    print("\nVERDICT:", json.dumps(verdict, ensure_ascii=False))
    print("saved ->", path)


if __name__ == "__main__":
    main()
